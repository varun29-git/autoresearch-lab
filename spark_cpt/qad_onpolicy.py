"""On-policy reasoning recovery using the existing quantized-weight sampler.

The frozen dense teacher supervises every generated token, including wrong or
repetitive prefixes. This module supplies batches to the same full-vocabulary
QAD objective and exact checkpoint controller; it is not a new RL algorithm.
"""
from collections import Counter
import math

import numpy as np

from spark_cpt.rollout import rollout_attention


def generated_batches(sampler, batches, *, context_length, caps, seed):
    result, counts, languages = [], Counter(), Counter()
    for number, original in enumerate(batches):
        records = original['qad_prefixes']
        if len(records) != 1:
            raise ValueError('on-policy recovery currently requires microbatch=1')
        record = records[0]
        if record['bucket'] not in ('math', 'code'):
            # Keep all other domains on their admitted assistant-only corpus.
            result.append(original)
            counts.update(record['counts'])
            languages[record['language']] += 1
            continue
        prefix = record['ids']
        cap = caps[record['mode']]
        if len(prefix)+cap > context_length:
            raise ValueError('on-policy context cannot hold the complete prompt and response cap')
        with rollout_attention():
            output = sampler.generate([prefix], [cap], temperature=1., seed=seed+number)[0]
        if not output['ids'] or not all(math.isfinite(v) for v in output['logp']):
            raise RuntimeError('invalid quantized on-policy continuation')
        ids = prefix+output['ids']; size = len(ids)
        tokens = np.asarray(ids, dtype=np.int64)[None, :]
        targets = np.full((1, size), -100, dtype=np.int64)
        targets[0, len(prefix)-1:size-1] = output['ids']
        result.append(dict(inputs=tokens, targets=targets,
            positions=np.arange(size, dtype=np.int64)[None, :],
            segment_ids=np.zeros((1, size), dtype=np.int64), teach=targets != -100,
            qad_prefixes=records))
        n = len(output['ids'])
        counts['generated_targets'] += n
        counts['generated_rows'] += 1
        counts['capped_rows'] += not output['finished']
        counts['targets'] += n
        counts['content_tokens'] += size-1
        for field, value in (('bucket', record['bucket']), ('mode', record['mode']), ('language', record['language'])):
            counts[field+'/'+value] += n
        languages[record['language']] += 1
    if counts['targets'] != sum(int(np.count_nonzero(b['targets'] != -100)) for b in result):
        raise RuntimeError('on-policy target accounting differs')
    return result, counts, languages
