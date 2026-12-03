"""Find cross-source formatting copies before declaring code parents disjoint.

Uses exact canonicalization plus deterministic rare-shingle candidate retrieval.
Every approximate merge is confirmed with actual Jaccard overlap; the retrieval
heuristic is not a claim that all possible semantic duplicates have been found.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
import unicodedata

from spark_cpt.opd_validation_contract import digest, code_issues


def canonical_problem(text):
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'^Solve the following coding problem using the programming language python:\s*','',text.strip(),flags=re.I)
    text=re.split(r'\n\s*(?:Give the final code in one|Write a Python 3 (?:program|solution)|'
                  r'The input will be (?:stdin|given via stdin)|Now solve the problem)',text,1,flags=re.I)[0]
    text=re.sub(r'\\(?:ldots|dots|cdots|left|right|leq?|geq?|times|cdot|text|mathrm|operatorname)\b',' ',text)
    text=re.sub(r'([a-zA-Z])_\{?([a-zA-Z0-9]+)\}?',r'\1\2',text)
    return ' '.join(re.findall(r'[a-z0-9]+',text.lower()))


def shingles(text):
    tokens=canonical_problem(text).split()
    return {hashlib.blake2b(' '.join(tokens[i:i+5]).encode(),digest_size=8).digest()
            for i in range(max(0,len(tokens)-4))}


def cluster(documents,threshold=.85):
    parent={k:k for k in documents}
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    features={k:shingles(v) for k,v in documents.items()}
    frequency=Counter(g for values in features.values() for g in values)
    exact={};inverted=defaultdict(list);verified=[]
    for key,text in sorted(documents.items()):
        canonical=canonical_problem(text)
        exact_key=hashlib.sha256(canonical.encode()).hexdigest()
        if exact_key in exact:
            union(key,exact[exact_key]);verified.append(dict(a=key,b=exact[exact_key],kind='canonical_exact',similarity=1.))
        else:exact[exact_key]=key
        selected=heapq.nsmallest(16,(g for g in features[key] if frequency[g]<=128))
        votes=Counter(other for gram in selected for other in inverted[gram])
        for other,n in votes.items():
            if n<2 or find(key)==find(other):continue
            a,b=features[key],features[other]
            if not a or not b or min(len(a),len(b))/max(len(a),len(b))<threshold:continue
            score=len(a&b)/len(a|b)
            if score>=threshold:
                union(key,other);verified.append(dict(a=key,b=other,kind='shingle_jaccard',similarity=score))
        for gram in selected:inverted[gram].append(key)
    result=defaultdict(list)
    for key in documents:result[find(key)].append(key)
    return dict(result),verified


def build(pack,tokenizer,output):
    from tokenizers import Tokenizer
    from spark_cpt.prepare_opd_validation import user_text
    pack,output=Path(pack),Path(output);tok=Tokenizer.from_file(tokenizer)
    documents,metadata={},{}
    for split in ('train','monitor','final'):
        for line in (pack/(split+'.jsonl')).open():
            row=json.loads(line)
            if row['budget_bucket']!='code' or row['family'] in documents:continue
            documents[row['family']]=user_text(row,tok)
            metadata[row['family']]=dict(split=split,qualified=bool(row.get('reference_passed_all_cases')))
    groups,pairs=cluster(documents)
    train_keep,monitor_allowed,final_contaminated=set(),set(),set()
    for members in groups.values():
        splits={metadata[k]['split'] for k in members}
        if splits=={'train'}:
            choices=[k for k in members if not code_issues(documents[k])]
            if choices:train_keep.add(min(choices,key=lambda k:(not metadata[k]['qualified'],k)))
        if not splits&{'train','final'}:
            monitor_allowed.update(members)
        if 'final' in splits and len(splits)>1:
            final_contaminated.update(k for k in members if metadata[k]['split']=='final')
    report=dict(schema='code_parent_cluster_audit_v2',source_pack=str(pack),
        source_hashes={str(pack/(s+'.jsonl')):digest(pack/(s+'.jsonl')) for s in ('train','monitor','final')},
        source_parents=len(documents),clusters=len(groups),threshold=.85,
        train_keep_families=sorted(train_keep),monitor_allowed_families=sorted(monitor_allowed),
        family_to_cluster={member:'code-cluster/'+key for key,members in groups.items() for member in members},
        final_contaminated_families=sorted(final_contaminated),verified_merges=pairs,
        nontrivial_clusters={k:v for k,v in groups.items() if len(v)>1},
        semantic_duplicate_absence_claim=False)
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(source_parents=len(documents),clusters=len(groups),train_keep=len(train_keep),
        monitor_allowed=len(monitor_allowed),final_contaminated=len(final_contaminated),verified_merges=len(pairs))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('pack','tokenizer','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();build(a.pack,a.tokenizer,a.output)
