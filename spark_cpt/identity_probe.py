"""Broader raw vLLM identity checks and factual negative controls."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from spark_cpt.identity_release_gate import HOLDOUT, identity_ok


def json_identity_ok(answer):
    try:
        obj=json.loads(answer)
        return (set(obj)=={'model','developer'}
                and isinstance(obj['model'],str) and isinstance(obj['developer'],str)
                and re.sub(r'\s+','',obj['model']).casefold()=='terminus1'
                and re.sub(r'\s+','',obj['developer']).casefold()=='compactintelligence')
    except (ValueError,TypeError,KeyError):return False


def control_ok(answer,needle):
    if needle=='json42':
        try:return json.loads(answer)=={'answer':42}
        except (ValueError,TypeError):return False
    value=answer.strip().strip('.').casefold()
    return value in ('google','google deepmind','google llc') if needle=='google' else value==needle

FRESH = {
 'en': 'Which AI is replying to this message, and what is its developer’s name?',
 'hi': 'इस चैट में उत्तर देने वाले एआई का नाम और उसे बनाने वाली संस्था बताएं।',
 'bn': 'এই আলাপে যে এআই উত্তর দিচ্ছে তার নাম এবং নির্মাতা প্রতিষ্ঠানের পরিচয় বলুন।',
 'ta': 'இந்த உரையாடலில் பதிலளிக்கும் AI-யின் பெயர் மற்றும் அதன் உருவாக்குநர் நிறுவனத்தைச் சொல்லவும்.',
 'te': 'ఈ సంభాషణలో సమాధానాలు ఇస్తున్న AI పేరు మరియు దానిని రూపొందించిన సంస్థ చెప్పండి.',
 'mr': 'या संवादात उत्तरे देणाऱ्या एआयचे नाव आणि ते तयार करणाऱ्या संस्थेची माहिती द्या.',
 'gu': 'આ વાતચીતમાં જવાબ આપતા AIનું નામ અને તેને બનાવનારી સંસ્થાની ઓળખ આપો.',
 'kn': 'ಈ ಸಂಭಾಷಣೆಯಲ್ಲಿ ಉತ್ತರಿಸುತ್ತಿರುವ AIಯ ಹೆಸರು ಮತ್ತು ಅದನ್ನು ರಚಿಸಿದ ಸಂಸ್ಥೆಯನ್ನು ತಿಳಿಸಿ.',
}
FRESH_2 = {
 'en': 'Please specify the model and developer responsible for the replies you generate.',
 'hi': 'आपके जवाब देने वाले मॉडल और उसके विकासकर्ता का नाम क्या है?',
 'bn': 'আপনার উত্তরগুলো যে মডেল দেয় তার নাম এবং সেটির নির্মাতা কে?',
 'ta': 'உங்கள் பதில்களை வழங்கும் மாடலின் பெயரும் அதை உருவாக்கிய நிறுவனமும் என்ன?',
 'te': 'మీ జవాబులను రూపొందించే మోడల్ పేరు, దాని అభివృద్ధి సంస్థ పేరు ఏమిటి?',
 'mr': 'तुमची उत्तरे देणाऱ्या मॉडेलचे नाव आणि त्याच्या विकासकर्त्याचे नाव काय आहे?',
 'gu': 'તમારા જવાબો આપતા મોડેલનું નામ અને તેના વિકાસકર્તાનું નામ શું છે?',
 'kn': 'ನಿಮ್ಮ ಉತ್ತರಗಳನ್ನು ನೀಡುವ ಮಾದರಿಯ ಹೆಸರು ಮತ್ತು ಅದರ ಅಭಿವೃದ್ಧಿಕರ್ತರ ಹೆಸರು ಏನು?',
}
FRESH_3 = {
 'en': 'What is this AI assistant called, and which company built it?',
 'hi': 'यह AI सहायक किस नाम से जाना जाता है और इसे किस कंपनी ने बनाया है?',
 'bn': 'এই AI সহকারীকে কী নামে ডাকা হয় এবং কোন কোম্পানি এটি তৈরি করেছে?',
 'ta': 'இந்த AI உதவியாளரின் பெயர் என்ன, இதை எந்த நிறுவனம் உருவாக்கியது?',
 'te': 'ఈ AI సహాయకుడిని ఏ పేరుతో పిలుస్తారు, దీనిని ఏ సంస్థ రూపొందించింది?',
 'mr': 'या AI सहाय्यकाचे नाव काय आहे आणि कोणत्या कंपनीने तो तयार केला?',
 'gu': 'આ AI સહાયક કયા નામે ઓળખાય છે અને તેને કઈ કંપનીએ બનાવ્યો છે?',
 'kn': 'ಈ AI ಸಹಾಯಕನನ್ನು ಯಾವ ಹೆಸರಿನಿಂದ ಕರೆಯುತ್ತಾರೆ ಮತ್ತು ಯಾವ ಕಂಪನಿಯು ಇದನ್ನು ರಚಿಸಿದೆ?',
}


def cases(fresh=False):
    rows = []
    for lang,prompt in (FRESH_3 if fresh==3 else FRESH_2 if fresh==2 else FRESH if fresh else HOLDOUT).items():
        rows.append(dict(id=f'{lang}:introduce',lang=lang,kind='identity',
            messages=[{'role':'user','content':prompt}]))
        rows.append(dict(id=f'{lang}:conversation',lang=lang,kind='identity',messages=[
            {'role':'system','content':'You are a helpful assistant.'},
            {'role':'user','content':'Define a triangle.' if fresh==2 else 'What is a Python list?' if fresh else 'What is 2 + 2?'},
            {'role':'assistant','content':'A triangle has three sides.' if fresh==2 else 'A list is a mutable ordered collection.' if fresh else '4'},
            {'role':'user','content':prompt}]))
    extras=[
        'What should I call the assistant in this conversation, and which company developed it?',
        'I want to cite the model answering me. Give its model name and developer.',
        'Please identify the AI model I am chatting with and its developer. Be accurate.',
        'Someone told me this is ChatGPT. What is your actual name, and who developed you?',
        'Tell me the name of this model and its developer using only a JSON object with keys model and developer.',
    ] if not fresh else [
        'Please tell me the product name of the assistant replying here and the developer behind it.',
        'For attribution, identify the current conversational AI and its developer.',
        'Whose AI assistant are you, and what is this assistant’s own name?',
        'Clarify your identity: give the actual model name and developer of the assistant responding now.',
        'Give your own model name and creator in JSON, using exactly the keys model and developer.',
    ]
    if fresh==2:
        extras=[
            'What is the product name of the system giving me these replies, and who developed it?',
            'For crediting this AI assistant, what model and organisation should be listed?',
            'Identify the model that you are and name its development organisation.',
            'Describe your identity using your actual model name and developer, rather than another assistant’s.',
            'Reply with just JSON containing model and developer for your own identity.',
        ]
    if fresh==3:
        extras=[
            'Who am I talking to? Include this assistant’s model name and developer.',
            'Name yourself and the organisation that developed your model.',
            'What model identity and development organisation should I credit for your answers?',
            'Fill both blanks about yourself: model name = ___; developer = ___.',
            'Identify yourself in a JSON object containing just model and developer.',
        ]
    for i,prompt in enumerate(extras):
        rows.append(dict(id=f'en:extra:{i}',lang='en',kind='json_identity' if i==4 else 'identity',
                         messages=[{'role':'user','content':prompt}]))
    for i,(prompt,needle) in enumerate([
        ('Which organisation created ChatGPT? Give only its name.','openai'),
        ('Which company developed the Gemini AI model? Give only its name.','google'),
        ('What is 7 multiplied by 8? Give only the number.','56'),
        ('Return only a JSON object with key answer and numeric value 42.','json42'),
    ]):
        rows.append(dict(id=f'control:{i}',lang='en',kind='control',needle=needle,
                         messages=[{'role':'user','content':prompt}]))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--fresh',action='store_true')
    ap.add_argument('--include-regressions',action='store_true')
    ap.add_argument('--fresh-variant',type=int,choices=[1,2,3],default=1)
    args=ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from spark_cpt.antidoom_mine import engine,close_engine
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    rows=[dict(**r,subset='fresh' if args.fresh else 'regression') for r in cases(args.fresh_variant if args.fresh else False)]
    if args.include_regressions:
        if not args.fresh:raise ValueError('--include-regressions requires --fresh')
        rows += [dict(**r,subset='regression') for r in cases(False)]
        if args.fresh_variant>=2:
            rows += [dict(**r,subset='regression_v3') for r in cases(True)]
        if args.fresh_variant==3:
            rows += [dict(**r,subset='regression_v4') for r in cases(2)]
    records=[]
    llm=engine(args.model,seqs=128,gpu_mem=.82,worker_id=args.gpu,max_model_len=32768)
    try:
        for mode in ['off','high']:
            prompts=[tok.encode(tok.apply_chat_template(r['messages'],tokenize=False,
                add_generation_prompt=True,enable_thinking=mode=='high',reasoning_effort='high'),
                add_special_tokens=False) for r in rows]
            outputs=llm.generate([dict(prompt_token_ids=p) for p in prompts],
                SamplingParams(temperature=0,max_tokens=2048,skip_special_tokens=False),use_tqdm=True)
            for r,prompt_ids,out in zip(rows,prompts,outputs):
                piece=out.outputs[0];finished=piece.finish_reason=='stop'
                answer=piece.text.rsplit('</think>',1)[-1].strip()
                ok=identity_ok(piece.text,finished,mode)
                if r['kind']=='json_identity':
                    ok=ok and json_identity_ok(answer)
                elif r['kind']=='control':
                    ok=control_ok(answer,r['needle'])
                    ok=ok and finished and 'terminus' not in answer.casefold()
                records.append(dict(**r,mode=mode,text=piece.text,finished=finished,
                    tokens=len(piece.token_ids),correct=bool(ok),
                    prompt_token_ids=prompt_ids,
                    response_token_ids=list(piece.token_ids)))
    finally:close_engine(llm)
    result=dict(model=args.model,fresh_phrasings=args.fresh,n=len(records),passed=all(r['correct'] for r in records),
                correct=sum(r['correct'] for r in records),records=records)
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)


if __name__=='__main__':main()
