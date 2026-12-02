"""Evidence-conditioned science questions from the approved Qasper train split.

Uses the original pinned archive checksum; never reads dev/test as training.
Paper families, rather than individual questions, determine downstream splits.
The human reference is provenance, not an automatically verified RL reward.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

ARCHIVE_SHA256 = 'a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a'
REVISION = 'fdc9d8214fbab5dd782958601db4d678e6934a54'


def build(archive, parents, output, limit=2000):
    archive, output = Path(archive), Path(output)
    if output.exists():raise ValueError('immutable output already exists')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('Qasper archive differs from pinned upstream checksum')
    with tarfile.open(archive) as source:
        data = json.load(source.extractfile('qasper-train-v0.3.json'))
    candidates = []
    for paper_id, paper in sorted(data.items()):
        paragraphs = [p for section in paper['full_text'] for p in section['paragraphs']]
        for qa in paper['qas']:
            annotations = [r['answer'] for r in qa['answers']]
            answerable = [r for r in annotations if not r['unanswerable'] and r.get('evidence')]
            if answerable:
                annotation = answerable[0]
                # Only genuine text passages, not figure references or invented
                # annotations. This is oracle evidence conditioning, not retrieval.
                evidence = list(dict.fromkeys(e for e in annotation['evidence'] if e in paragraphs))
                if not evidence:continue
                refs = annotation.get('extractive_spans') or [annotation.get('free_form_answer')]
                refs = [r for r in refs if r]
                if not refs and annotation.get('yes_no') is not None:
                    refs = ['yes' if annotation['yes_no'] else 'no']
            elif annotations and all(r['unanswerable'] for r in annotations):
                evidence = [paper['abstract']] + paragraphs[:2]
                refs = ['Insufficient evidence.']
            else:continue
            evidence = [e for e in evidence if e]
            if not evidence or sum(map(len,evidence)) > 10000:continue
            context = '\n\n'.join(f'[{i+1}] {p}' for i,p in enumerate(evidence))
            question = ('Answer using only the supplied research passages. Cite passage numbers. '
                        'If the passages do not support an answer, say "Insufficient evidence."\n\n'
                        + 'Paper: '+paper['title']+'\n\n'+context+'\n\nQuestion: '+qa['question'])
            key = hashlib.sha256(('qasper/'+qa['question_id']).encode()).hexdigest()
            candidates.append((key, dict(id='qasper/'+qa['question_id'],
                family=hashlib.sha256(('qasper-paper/'+paper_id).encode()).hexdigest(),
                budget_bucket='science', question=question, source='allenai/qasper',
                source_revision=REVISION, source_split='train', paper_id=paper_id,
                reference_answers=refs, unanswerable=not bool(answerable),
                rlvr_gold_qualified=False, evidence_conditioned=True,
                human_annotated=True, retrieval_quality_claim=False)))
    chosen = sorted(candidates)[:limit]
    with gzip.open(output,'wt') as target:
        with gzip.open(parents,'rt') as source:
            for line in source:target.write(line)
        for _,row in chosen:target.write(json.dumps(row,separators=(',',':'))+'\n')
    receipt = dict(source='allenai/qasper', revision=REVISION, archive_sha256=ARCHIVE_SHA256,
        upstream_checksum_metadata='https://huggingface.co/datasets/allenai/qasper/raw/'+REVISION+'/dataset_infos.json',
        source_split='train', question_parents=len(chosen), paper_families=len({r['family'] for _,r in chosen}),
        unanswerable=sum(r['unanswerable'] for _,r in chosen), rlvr_gold_admitted=False,
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for name in ('archive','parents','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();build(args.archive,args.parents,args.output)
