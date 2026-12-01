"""Small native-language arithmetic foundations with exact generated solutions.

No benchmark questions, model-generated golds or fabricated reasoning are used.
Original-domain heldout remains the overnight selection criterion.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random

TEMPLATES = {
 'hi': ('{a} और {b} को जोड़ें। परिणाम क्या है?', '{a} और {b} का गुणा करें। परिणाम क्या है?', 'पहले {a} और {b} का गुणा करें, फिर परिणाम में से {c} घटाएँ। अंतिम परिणाम क्या है?'),
 'mr': ('{a} आणि {b} यांची बेरीज करा. उत्तर किती आहे?', '{a} आणि {b} यांचा गुणाकार करा. उत्तर किती आहे?', 'प्रथम {a} आणि {b} यांचा गुणाकार करा, नंतर त्या उत्तरातून {c} वजा करा. अंतिम उत्तर किती आहे?'),
 'bn': ('{a} এবং {b} যোগ করুন। ফলাফল কত?', '{a} এবং {b} গুণ করুন। ফলাফল কত?', 'প্রথমে {a} এবং {b} গুণ করুন, তারপর ফলাফল থেকে {c} বিয়োগ করুন। চূড়ান্ত ফলাফল কত?'),
 'gu': ('{a} અને {b} નો સરવાળો કરો. જવાબ કેટલો છે?', '{a} અને {b} નો ગુણાકાર કરો. જવાબ કેટલો છે?', 'પહેલા {a} અને {b} નો ગુણાકાર કરો, પછી તે જવાબમાંથી {c} બાદ કરો. અંતિમ જવાબ કેટલો છે?'),
 'ta': ('{a} மற்றும் {b} ஆகியவற்றைக் கூட்டுங்கள். விடை என்ன?', '{a} மற்றும் {b} ஆகியவற்றைப் பெருக்குங்கள். விடை என்ன?', 'முதலில் {a} மற்றும் {b} ஆகியவற்றைப் பெருக்கி, அந்த விடையிலிருந்து {c} ஐக் கழிக்கவும். இறுதி விடை என்ன?'),
 'te': ('{a} మరియు {b} లను కలపండి. సమాధానం ఎంత?', '{a} మరియు {b} లను గుణించండి. సమాధానం ఎంత?', 'మొదట {a} మరియు {b} లను గుణించి, ఆ ఫలితం నుండి {c} తీసివేయండి. చివరి సమాధానం ఎంత?'),
 'kn': ('{a} ಮತ್ತು {b} ಅನ್ನು ಕೂಡಿಸಿ. ಉತ್ತರ ಎಷ್ಟು?', '{a} ಮತ್ತು {b} ಅನ್ನು ಗುಣಿಸಿ. ಉತ್ತರ ಎಷ್ಟು?', 'ಮೊದಲು {a} ಮತ್ತು {b} ಅನ್ನು ಗುಣಿಸಿ, ನಂತರ ಆ ಫಲಿತಾಂಶದಿಂದ {c} ಅನ್ನು ಕಳೆಯಿರಿ. ಅಂತಿಮ ಉತ್ತರ ಎಷ್ಟು?'),
}


def problems(per_level=80):
    rng=random.Random('verified-arithmetic-v1');seen=set()
    for level in (1,2,3):
        made=0
        while made<per_level:
            a=rng.randint(2,99 if level==1 else 29);b=rng.randint(2,99 if level==1 else 29)
            c=rng.randint(1,a*b-1) if level==3 else 0
            if (level,a,b,c) in seen:continue
            seen.add((level,a,b,c));made+=1
            gold=a+b if level==1 else a*b-c
            steps=[f'{a} + {b} = {gold}'] if level==1 else [f'{a} * {b} = {a*b}']
            if level==3:steps.append(f'{a*b} - {c} = {gold}')
            yield level,a,b,c,gold,'\n'.join(steps)


def build(template,tokenizer,output):
    from spark_cpt.sft_render import Renderer
    from specialist_rl.overnight_data import render
    from specialist_rl.overnight_rewards import arithmetic_contradictions
    from specialist_rl.validate import audit_rows
    renderer=Renderer(template,tokenizer,16384);rows=[];replay=[]
    for level,a,b,c,gold,steps in problems():
        for lang,templates in TEMPLATES.items():
            for mode in ('low','off'):
                key=f'arithmetic-v1/{level}/{a}/{b}/{c}/{lang}'
                item={'id':key+('/off' if mode=='off' else ''),'pool':'math','lang':lang,'target':lang,
                      'source':'verified_arithmetic_v1','split':'train','check':'math','gold':str(gold),
                      'teacher_tokens':48,'difficulty_level':level,'arithmetic_operands':[a,b,c]}
                user=templates[level-1].format(a=a,b=b,c=c)+'\n\nGive the final answer in \\boxed{...}.'
                item=render(renderer,item,user,mode,256 if mode=='off' else 512);rows.append(item)
                completion=('' if mode=='off' else steps+'\n</think>')+f'\\boxed{{{gold}}}'
                assert not arithmetic_contradictions(completion)
                ids=renderer.tokenizer.encode(completion,add_special_tokens=False).ids+[1]
                # Keep replay a minority beside original worked solutions.
                if int(hashlib.sha256(item['id'].encode()).hexdigest()[:8],16)%8==0:
                    replay.append({'id':item['id'],'pool':'math','lang':lang,'prompt':item['prompt'],
                                   'completion':ids,'verified':'exact_program_generated_arithmetic'})
    audit=audit_rows(rows)
    if not audit['structural_ready']:raise ValueError(audit['errors'])
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for name,data in [('train.jsonl',rows),('replay.jsonl',replay)]:
        with (output/name).open('w') as handle:
            for row in data:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'rows':len(rows),'replay_rows':len(replay),'levels':[1,2,3],
            'languages':sorted(TEMPLATES),'structural_ready':True,'used_for_heldout_selection':False}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--template',required=True);p.add_argument('--tokenizer',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(build(a.template,a.tokenizer,a.output)),flush=True)
