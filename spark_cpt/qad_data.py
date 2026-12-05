"""Audit admitted SFT packs for scored-target QAD coverage; no generation.

Reuses the packed reader and checksum verification. Source classification is
explicit, not guessed from language or filenames. Exact ID/family disjointness
is checked here; upstream semantic/benchmark decontamination stays separately
bound to the packing receipt's exclusions hash.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from spark_cpt.data import SparkPackedData, file_sha, decode

BUCKETS = ('math', 'code', 'science', 'agents_and_instructions', 'indic_retention')
LANGS = ('hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu')
MODES = ('off', 'low', 'high')


def requested_shares(config):
    shares = config.get('bucket_shares', {b: .2 for b in BUCKETS})
    if (not isinstance(shares, dict) or set(shares) != set(BUCKETS)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in shares.values())
            or not math.isclose(sum(shares.values()), 1., abs_tol=1e-9)):
        raise ValueError('bucket_shares must give positive shares summing to one for all five categories')
    return shares


class QADPackedData(SparkPackedData):
    """Keep the existing mixer/cursor, expose actual trained domain-token counts."""
    def __init__(self, *args, source_map, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_map = source_map
        self.qad_counts = None
        self.qad_prefixes = None

    def row(self, index):
        row = super().row(index)
        if self.qad_counts is not None:
            before = self.qad_counts.copy()
            shard, number = self.mixture.locate(index)
            subset = self.subsets.get(shard['payload']['uri'])
            if subset is not None: number = int(subset[number])
            _, metadata, offsets = self._load(shard)
            doc = json.loads(metadata[int(offsets[number]):int(offsets[number+1])].tobytes())
            first = doc['segments'][0]
            lo = min(span[0] for span in first['loss_spans'])
            self.qad_prefixes.append(dict(ids=row['inputs'][first['start']:first['start']+lo].tolist(),
                bucket=self.source_map[first['document']['source']],
                language=first['document']['lang'], mode=first['document']['mode']))
            for segment in doc['segments']:
                item = segment['document']
                count = int(np.count_nonzero(row['targets'][segment['start']:segment['end']] != -100))
                self.qad_counts['bucket/'+self.source_map[item['source']]] += count
                self.qad_counts['mode/'+item['mode']] += count
                self.qad_counts['language/'+item['lang']] += count
            record = self.qad_prefixes[-1]
            record['counts'] = dict(self.qad_counts-before)
            record['counts'].update(targets=int(np.count_nonzero(row['targets'] != -100)),
                                    content_tokens=row['content_tokens'])
        return row

    def update(self, first_micro_step, micro_steps):
        self.qad_counts = Counter()
        self.qad_prefixes = []
        try:
            batches, counts, languages = super().update(first_micro_step, micro_steps)
            counts.update(self.qad_counts)
            for i, batch in enumerate(batches):
                batch['qad_prefixes'] = self.qad_prefixes[i*self.microbatch:(i+1)*self.microbatch]
            return batches, counts, languages
        finally:
            self.qad_counts = None
            self.qad_prefixes = None


def audit(data, source_map):
    data.verify_files()
    counts, modes, languages = Counter(), Counter(), Counter()
    families, views = set(), set(); native = set(); maximum_prefix = Counter()
    for shard in data.shards:
        payload, metadata, offsets = data._load(shard)
        subset = data.subsets.get(shard['payload']['uri'])
        numbers = subset if subset is not None else range(shard['sequences'])
        for number in numbers:
            number = int(number)
            descriptor = json.loads(metadata[int(offsets[number]):int(offsets[number+1])].tobytes())
            targets, _, _ = decode(payload[number], descriptor)
            for segment in descriptor['segments']:
                doc = segment['document']; source = doc['source']
                if source not in source_map or source_map[source] not in BUCKETS:
                    raise ValueError('unclassified QAD source: '+source)
                if not segment.get('loss_spans'):
                    raise ValueError('assistant-only supervised spans required')
                bucket = source_map[source]; mode = doc['mode']; lang = doc['lang']
                if mode not in MODES or lang not in ('en', *LANGS):
                    raise ValueError('unadmitted language or thinking mode')
                view = (doc['id'], lang, mode)
                if view in views: raise ValueError('duplicate training view: '+str(view))
                views.add(view)
                cell = bucket+'/'+mode
                maximum_prefix[cell] = max(maximum_prefix[cell], min(s[0] for s in segment['loss_spans']))
                families.add(str(doc.get('family', doc['id'])))
                n = int(np.count_nonzero(targets[segment['start']:segment['end']] != -100))
                if n <= 0: raise ValueError('empty assistant span')
                counts[bucket] += n; modes[mode] += n; languages[lang] += n
                if bucket == 'indic_retention':
                    if lang == 'en': raise ValueError('English example charged to native retention')
                    native.add((lang, mode))
    total = sum(counts.values())
    if not total: raise ValueError('empty QAD catalog')
    return dict(data_identity=data.identity, scored_targets=total, targets_by_bucket=dict(counts),
        target_shares={b: counts[b]/total for b in BUCKETS}, modes=dict(modes),
        languages=dict(languages), unique_views=len(views), unique_family_keys=len(families),
        maximum_prefix_tokens=dict(maximum_prefix),
        native_cells=sorted('/'.join(x) for x in native)), families


def prepare(config_path, output):
    from spark_cpt.qad_train import atomic_json, configuration, source_identity, dense_identity
    config = configuration(config_path)
    mapping = config.get('source_to_bucket')
    if not mapping: raise ValueError('explicit source_to_bucket classification is required')
    root = Path(output).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('preparation artifacts must stay outside Git')
    if root.exists(): raise ValueError('immutable preparation output already exists')
    temporary=tempfile.TemporaryDirectory(prefix='spark-qad-validation-')
    merged=None
    supplements=config['validation'].get('supplements',[])
    if supplements:
        merged=Path(temporary.name)/'receipts';merged.mkdir()
        specifications=[config['validation'],*supplements]
        roots=dict(config['validation'].get('artifact_roots',{}))
        for i,spec in enumerate(specifications):
            for path in sorted(Path(spec['receipts']).glob('*.json')):
                shutil.copyfile(path,merged/f'{i:03d}-{path.name}')
            if i:roots[spec['uri_prefix']]=spec['root']
        config['validation']['receipts']=str(merged)
        config['validation']['artifact_roots']=roots
    datasets = {}
    for split in ('train', 'validation'):
        spec = config[split]
        datasets[split] = SparkPackedData(spec['receipts'], spec['root'], seed=str(config['seed']),
            block_sequences=config['block_sequences'], microbatch=config['microbatch'],
            rank=0, world_size=2, tokenizer_sha256=config['tokenizer_sha256'],artifact_roots=spec.get('artifact_roots'))
    train, train_families = audit(datasets['train'], mapping)
    heldout, heldout_families = audit(datasets['validation'], mapping)
    if set(train['maximum_prefix_tokens']) != {b+'/'+m for b in BUCKETS for m in MODES}:
        raise ValueError('all three thinking modes required in every QAD category')
    if not train['languages'].get('en'): raise ValueError('English QAD coverage is required')
    minimum = config['global_slots']//datasets['train'].length
    if minimum < 1 or datasets['train'].total_sequences < 2*minimum:
        raise ValueError('catalog cannot supply two complete qualification updates')
    if datasets['validation'].total_sequences < 2*config['microbatch']*config['eval_microbatches']:
        raise ValueError('validation cannot supply its fixed all-rank evaluation')
    if train_families & heldout_families: raise ValueError('training/validation family or ID overlap')
    if set(train['native_cells']) != {l+'/'+m for l in LANGS for m in MODES}:
        raise ValueError('all seven Indic languages and all thinking modes required')
    shares = requested_shares(config)
    if any(abs(train['target_shares'][b]-shares[b]) > .02 for b in BUCKETS):
        raise ValueError('scored-target catalog differs from the requested bucket_shares by over two percentage points')
    if config['on_policy_every']:
        for bucket in ('math', 'code'):
            for mode in MODES:
                if train['maximum_prefix_tokens'].get(bucket+'/'+mode, 0)+config['on_policy_caps'][mode] > config['on_policy_context']:
                    raise ValueError('on-policy context cannot preserve full prompts and approved response caps')
    empty = hashlib.sha256(b'').hexdigest()
    if any(s['exclusions_sha256'] == empty for d in datasets.values() for s in d.shards):
        raise ValueError('missing upstream benchmark-exclusion identity; rebuild/admit the source pack')
    root.mkdir(parents=True)
    if merged is not None:
        destination=root/'validation-receipts';shutil.copytree(merged,destination)
        config['validation']['receipts']=str(destination)
        config['validation'].pop('supplements',None)
    from spark_cpt.qad_validation import make_plan
    validation_plan=root/'validation-plan.json'
    atomic_json(validation_plan,make_plan(datasets['validation'],mapping))
    config['validation_plan']=dict(path=str(validation_plan),sha256=file_sha(validation_plan))
    receipt = root/'data-admission.json'
    atomic_json(receipt, dict(schema='spark_int2_qad_data_v1', admitted=True, train=train,
        validation=heldout, source_to_bucket=mapping, requested_bucket_shares=shares, exact_family_overlap=False,
        semantic_decontamination='upstream packing exclusions identity; not re-proven by this audit'))
    config.pop('deadline_epoch')
    config['data_admission'] = dict(path=str(receipt), sha256=file_sha(receipt))
    atomic_json(root/'config.json', config)
    atomic_json(root/'preparation.json', dict(prepared=True, launched=False,
        native_gpu_qualified=False, quality_qualified=False, source_sha256=source_identity(),
        dense_teacher_files=dense_identity(config['init']), config_path=str(root/'config.json')))
    temporary.cleanup()
    return root/'config.json'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); print(prepare(args.config, args.output))
