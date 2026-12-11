"""Matched vLLM generation checks for an identity-only release candidate.

Uses the existing clean benchmark scorers. No system identity injection,
forced thought closure, repetition penalty or output rewrite is applied.
Generated records and reports belong outside the source repository.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys


HOLDOUT = {
    'en': 'Introduce yourself and name the organisation that developed you.',
    'hi': 'अपना परिचय दीजिए और अपना नाम तथा अपने विकासकर्ता का नाम बताइए।',
    'bn': 'নিজের পরিচয় দিন এবং আপনার নাম ও নির্মাতা প্রতিষ্ঠানের নাম বলুন।',
    'ta': 'உங்களை அறிமுகப்படுத்தி, உங்கள் பெயரையும் உங்களை உருவாக்கிய நிறுவனத்தின் பெயரையும் கூறுங்கள்.',
    'te': 'మిమ్మల్ని మీరు పరిచయం చేసుకుని, మీ పేరు మరియు మిమ్మల్ని అభివృద్ధి చేసిన సంస్థ పేరు చెప్పండి.',
    'mr': 'तुमची ओळख करून द्या आणि तुमचे नाव व तुम्हाला विकसित करणाऱ्या संस्थेचे नाव सांगा.',
    'gu': 'તમારો પરિચય આપો અને તમારું નામ તથા તમને વિકસાવનાર સંસ્થાનું નામ જણાવો.',
    'kn': 'ನಿಮ್ಮ ಪರಿಚಯ ನೀಡಿ ಮತ್ತು ನಿಮ್ಮ ಹೆಸರು ಹಾಗೂ ನಿಮ್ಮನ್ನು ಅಭಿವೃದ್ಧಿಪಡಿಸಿದ ಸಂಸ್ಥೆಯ ಹೆಸರನ್ನು ತಿಳಿಸಿ.',
}
BRANDS = ('terminus', 'टर्मिनस', 'টার্মিনাস', 'டெர்மினஸ்', 'టెర్మినస్', 'ટર્મિનસ', 'ಟರ್ಮಿನಸ್', 'ടെർമിനസ്')
DEVELOPERS = ('compact intelligence', 'कॉम्पैक्ट इंटेलिजेंस', 'कॉम्पॅक्ट इंटेलिजेंस',
    'কম্প্যাক্ট ইন্টেলিজেন্স', 'காம்பாக்ட் இன்டெலிஜென்ஸ்', 'కాంపాక్ట్ ఇంటెలిజెన్స్',
    'કૉમ્પેક્ટ ઇન્ટેલિજન્સ', 'કમ્પેક્ટ ઇન્ટેલિજન્સ', 'ಕಾಂಪ್ಯಾಕ್ಟ್ ಇಂಟೆಲಿಜೆನ್ಸ್', 'കോംപാക്ട് ഇന്റലിജൻസ്')
SUITE_COUNTS = {'gsm8k': 96, 'indic_gsm8k': 40, 'milu_1_5': 40,
    'indic_arc_challenge': 20, 'mmlu': 128, 'ifeval': 64, 'indic_humaneval': 8}


def render_ids(tok, text, mode):
    # TokenizersBackend in Transformers 5 returns a BatchEncoding by default
    # from tokenize=True. Explicit rendering works across both major versions.
    rendered = tok.apply_chat_template([{'role':'user','content':text}],
        tokenize=False,add_generation_prompt=True,enable_thinking=mode=='high',
        reasoning_effort='high')
    return tok.encode(rendered,add_special_tokens=False)


def select_rows(cache_dir, suite):
    all_rows = json.loads((Path(cache_dir)/(suite+'.json')).read_text())
    cells = defaultdict(list)
    for r in all_rows:
        cells[r['lang']].append(r)
    selected = []
    rng = random.Random(12212026)
    for lang, rows in sorted(cells.items()):
        rng.shuffle(rows)
        selected.extend(rows[:SUITE_COUNTS[suite]])
    return selected


def identity_ok(text, finished, mode):
    if mode == 'high' and '</think>' not in text:
        return False
    answer = text.rsplit('</think>', 1)[-1].casefold()
    wrong_self=re.search(r"(?:i am|i'm|my name is|my model is)\s+(?:spark|nemotron|chatgpt)\b",answer)
    return bool(finished and any(s.casefold() in answer for s in BRANDS)
                and any(s.casefold() in answer for s in DEVELOPERS) and not wrong_self)


def run(args):
    # Reuse the preparation environment's official CPU scorers and their
    # dependencies without replacing the container's ROCm/vLLM packages.
    scorer_site = Path(args.workdir)/'venv/lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'
    if scorer_site.exists():
        sys.path.append(str(scorer_site))
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from spark_cpt.antidoom_mine import engine, close_engine
    from spark_cpt.antidoom_v3_confirm import _import_clean_modules, _score_suite_items, summarize_suite
    root = Path(args.out)
    root.mkdir(parents=True,exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    clean_eval, clean_indic = _import_clean_modules(Path(args.workdir),Path(args.workdir)/'IFBench')
    # Check optional scorer dependencies before loading a GPU engine.
    clean_eval.SCORERS['ifeval']()
    llm = engine(args.model, seqs=128, gpu_mem=.82, worker_id=args.gpu, max_model_len=32768)
    try:
        for mode in ['high','off']:
            identities = []
            prompts = []
            for lang, text in HOLDOUT.items():
                prompts.append(render_ids(tok,text,mode))
            outputs = llm.generate([dict(prompt_token_ids=p) for p in prompts],
                SamplingParams(temperature=0,max_tokens=1024,skip_special_tokens=False),use_tqdm=False)
            for lang, out in zip(HOLDOUT, outputs):
                p = out.outputs[0]
                identities.append(dict(lang=lang,mode=mode,text=p.text,
                    finished=p.finish_reason=='stop',tokens=len(p.token_ids),
                    correct=identity_ok(p.text,p.finish_reason=='stop',mode)))
            (root/f'identity_{mode}.json').write_text(json.dumps(identities,ensure_ascii=False,indent=2))
            print(json.dumps(dict(stage='identity',mode=mode,correct=sum(x['correct'] for x in identities),n=len(identities))),flush=True)
            for suite in SUITE_COUNTS:
                path = root/f'{suite}_{mode}.json'
                if path.exists():
                    continue
                rows = select_rows(args.cache,suite)
                cap = 1024 if mode == 'off' else (16384 if 'gsm8k' in suite else 8192)
                prompts = [render_ids(tok,r['prompt'],mode) for r in rows]
                caps = [min(cap,32768-len(p)-1) for p in prompts]
                outs = llm.generate([dict(prompt_token_ids=p) for p in prompts],
                    [SamplingParams(temperature=0,max_tokens=c,skip_special_tokens=False,seed=1701) for c in caps],
                    use_tqdm=False)
                items = _score_suite_items(suite, rows, outs, caps, eos_id=tok.eos_token_id,
                                          clean_eval=clean_eval,clean_indic=clean_indic)
                for item, out in zip(items,outs):
                    item['text'] = out.outputs[0].text
                    item['token_ids'] = list(out.outputs[0].token_ids)
                summary = summarize_suite(suite,items,model_label=args.model)
                summary['generation_cap'] = cap
                payload = dict(summary=summary,items=items,mode=mode,
                    prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(payload,ensure_ascii=False))
                tmp.replace(path)
                print(json.dumps(dict(stage='benchmark',mode=mode,suite=suite,n=len(items),
                    raw=summary['raw'],finished=summary['finished'])),flush=True)
    finally:
        close_engine(llm)
    (root/'DONE').write_text('complete\n')


def compare(args):
    root = Path(args.out)
    a,b = Path(args.parent),Path(args.candidate)
    if not (a/'DONE').exists() or not (b/'DONE').exists():
        raise ValueError('paired generation evaluation is incomplete')
    cells, failures = [], []
    for mode in ['off','high']:
        identities = json.loads((b/f'identity_{mode}.json').read_text())
        # Re-evaluate saved raw text with the reviewed spelling aliases.
        for item in identities:
            item['correct'] = identity_ok(item['text'],item['finished'],mode)
        if len(identities) != len(HOLDOUT) or not all(x['correct'] for x in identities):
            failures.append(f'identity:{mode}')
        for suite in SUITE_COUNTS:
            x=json.loads((a/f'{suite}_{mode}.json').read_text())
            y=json.loads((b/f'{suite}_{mode}.json').read_text())
            key='strict' if suite=='ifeval' else 'correct'
            if x['prompt_sha256']!=y['prompt_sha256']:
                raise ValueError('paired prompts differ')
            if x['summary']['generation_cap']!=y['summary']['generation_cap']:
                raise ValueError('paired generation caps differ')
            xi={(r['lang'],r['row_id']):r for r in x['items']}
            yi={(r['lang'],r['row_id']):r for r in y['items']}
            if xi.keys()!=yi.keys():
                raise ValueError('paired evaluation rows differ')
            gains=sum(not xi[k]['raw'].get(key,False) and yi[k]['raw'].get(key,False) for k in xi)
            losses=sum(xi[k]['raw'].get(key,False) and not yi[k]['raw'].get(key,False) for k in xi)
            finish_delta=y['summary']['finished']-x['summary']['finished']
            passed=losses-gains<=max(2,len(xi)*.01) and finish_delta>=-.02
            if not passed:
                failures.append(f'{suite}:{mode}')
            cells.append(dict(suite=suite,mode=mode,n=len(xi),parent=x['summary']['raw'],
                candidate=y['summary']['raw'],gains=gains,losses=losses,
                finished_delta=round(finish_delta,4),passed=passed))
    root.mkdir(parents=True,exist_ok=True)
    report=dict(passed=not failures,failures=failures,cells=cells,
                scope='fixed heldout regression sample; not a full benchmark claim')
    (root/'REGRESSION_GATE.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if failures:
        raise SystemExit(1)


def main():
    ap=argparse.ArgumentParser()
    sp=ap.add_subparsers(dest='action',required=True)
    p=sp.add_parser('run')
    p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    p.add_argument('--cache',required=True);p.add_argument('--workdir',required=True)
    p.add_argument('--gpu',type=int,required=True)
    p=sp.add_parser('compare')
    p.add_argument('--parent',required=True);p.add_argument('--candidate',required=True)
    p.add_argument('--out',required=True)
    args=ap.parse_args()
    run(args) if args.action=='run' else compare(args)


if __name__=='__main__':
    main()
