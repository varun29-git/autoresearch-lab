"""Freeze completed public-code qualifications into a new CPU-only catalog.

The reader tolerates an incomplete concurrent tail, admits only complete mode
triplets, and never mutates either the original catalog or the active learner.
"""
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path

from spark_cpt.opd_validation_contract import digest,load_manifest
from spark_cpt.rlvr_data import records
from spark_cpt.rlvr_policy import MODES,canonical,parent_counts


def freeze(base,intake,output,*,validation):
    base,intake,output=map(Path,(base,intake,output))
    if output.exists():raise ValueError('immutable expanded RLVR catalog already exists')
    receipt=json.loads((base/'receipt.json').read_text())
    if not receipt.get('admitted') or digest(base/'train.jsonl.gz')!=receipt['files']['train']['sha256']:
        raise ValueError('base RLVR catalog changed')
    proof=intake/'public-provenance.json';proof_hash=digest(proof)
    grouped=defaultdict(dict)
    with (intake/'verified.jsonl').open() as source:
        for line in source:
            if not line.endswith('\n'):break
            row=json.loads(line)
            if (row.get('public_payload_provenance_sha256')!=proof_hash or row['split']!='train'
                    or not row.get('reference_passed_all_cases') or not row.get('empty_program_failed')
                    or row['full_case_count']!=len(row['gold']['tests'])):
                raise ValueError('unqualified public code result')
            grouped[row['family']][row['mode']]=row
    existing=list(records(base/'train.jsonl.gz'));parents={r['family'] for r in existing if r['rlvr_bucket']=='code'}
    added=[row for family,modes in sorted(grouped.items()) if family not in parents and set(modes)==set(MODES)
           for row in modes.values()]
    if not added:raise ValueError('no newly completed independent code parents')
    combined=existing+added
    load_manifest(validation,forbidden_families={r['family'] for r in combined})
    output.mkdir(parents=True)
    snapshot=output/'qualified-code-snapshot.jsonl'
    snapshot.write_text(''.join(canonical(r)+'\n' for r in added))
    path=output/'train.jsonl.gz'
    with gzip.open(path,'wt',compresslevel=1) as target:
        for row in sorted(combined,key=lambda r:r['id']):target.write(canonical(row)+'\n')
    result=dict(receipt,files=dict(train=dict(path=str(path),sha256=digest(path))),rows=len(combined),
        counts=dict(Counter(r['rlvr_bucket']+'/'+r['mode'] for r in combined)),parents=parent_counts(combined),
        parent_receipt_sha256=digest(base/'receipt.json'),new_public_code_parents=len(added)//3,
        source_hashes={**receipt['source_hashes'],str(proof):proof_hash,str(snapshot):digest(snapshot)},
        finalizer_sha256=digest(__file__),activation='prepared_not_active')
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
