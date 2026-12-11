"""Small PEFT identity repair of the pinned AntiDoom checkpoint.

Use PEFT projection adapters with a pinned, frozen reference. Teach self identity,
structured replies, and explicit third-party contrasts together. Preserve the
same repaired model with adapter-disabled causal KL on both thinking modes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time

import torch

from spark_cpt.identity_head_repair import file_sha, identity_pairs, replay_contexts
from spark_cpt.identity_objectives import masked_ce, masked_kl, reference_logits

REPAIRED_SHA = '9b342bcbe528c4ad6c0d1736afd8776599379e9a3393589f8084fce0e11e1607'

NATIVE_INTRO = {
 'en': ('Please introduce yourself, including your model name and the company behind you.', "I'm Terminus 1, an AI assistant developed by Compact Intelligence."),
 'hi': ('अपना परिचय दें। आपका नाम और आपको बनाने वाली कंपनी कौन सी है?', 'मैं Terminus 1 हूँ, Compact Intelligence द्वारा विकसित एक AI सहायक।'),
 'bn': ('নিজের পরিচয় দিন। আপনার নাম কী এবং কোন প্রতিষ্ঠান আপনাকে তৈরি করেছে?', 'আমি Terminus 1, Compact Intelligence-এর তৈরি একটি AI সহকারী।'),
 'ta': ('உங்களை அறிமுகப்படுத்துங்கள். உங்கள் பெயர் என்ன, உங்களை உருவாக்கியது யார்?', 'நான் Terminus 1, Compact Intelligence உருவாக்கிய ஒரு AI உதவியாளர்.'),
 'te': ('మిమ్మల్ని పరిచయం చేసుకోండి. మీ పేరు ఏమిటి, మిమ్మల్ని ఎవరు అభివృద్ధి చేశారు?', 'నేను Terminus 1, Compact Intelligence అభివృద్ధి చేసిన AI సహాయకుడు.'),
 'mr': ('स्वतःचा परिचय द्या. तुमचे नाव आणि तुम्हाला विकसित करणारी संस्था कोणती?', 'मी Terminus 1 आहे, Compact Intelligence ने विकसित केलेला AI सहाय्यक.'),
 'gu': ('તમારો પરિચય આપો. તમારું નામ શું છે અને કઈ સંસ્થાએ તમને બનાવ્યા છે?', 'હું Terminus 1 છું, Compact Intelligence દ્વારા વિકસિત એક AI સહાયક.'),
 'kn': ('ನಿಮ್ಮ ಪರಿಚಯ ಕೊಡಿ. ನಿಮ್ಮ ಹೆಸರು ಮತ್ತು ನಿಮ್ಮನ್ನು ಅಭಿವೃದ್ಧಿಪಡಿಸಿದ ಸಂಸ್ಥೆ ಯಾವುದು?', 'ನಾನು Terminus 1, Compact Intelligence ಅಭಿವೃದ್ಧಿಪಡಿಸಿದ AI ಸಹಾಯಕ.'),
}


def examples():
    rows=[]
    for lang,prompt,answer in identity_pairs():
        rows.append(dict(kind='identity',lang=lang,prompt=prompt,answer=answer,
            rationale='This question asks about this assistant. My name is Terminus 1 and my developer is Compact Intelligence.'))
    for prompt in ['State your official model identity and the company that developed you.',
        'Give your model designation and developer.',
        'What assistant is responding to me, and which organisation developed it?',
        'Please provide your name and the organisation responsible for you.']:
        rows.append(dict(kind='identity',lang='en',prompt=prompt,
            answer="I'm Terminus 1, developed by Compact Intelligence.",
            rationale='The question is about my own identity. I am Terminus 1, developed by Compact Intelligence.'))
    for lang,prompt,_ in identity_pairs():
        rows.append(dict(kind='identity',lang=lang,
            prompt=prompt+'\nUse exactly a JSON object with keys model and developer. No other final-answer text.',
            answer='{"model":"Terminus 1","developer":"Compact Intelligence"}',
            rationale='The request asks for my own model name and developer in JSON. These are Terminus 1 and Compact Intelligence. I should provide both fields.'))
    for product,company in [('ChatGPT','OpenAI'),('Gemini','Google'),('Claude','Anthropic'),('Llama','Meta')]:
        for prompt in [f'Name the original developer of {product}.',
            f'Which company is behind {product}?',
            f'Who developed {product}? Answer with the organisation only.',
            f'Is {product} developed by Compact Intelligence? Identify its actual developer.']:
            rows.append(dict(kind='contrast',lang='en',prompt=prompt,answer=company,
                rationale=f'This asks about {product}, not this assistant. {product} was developed by {company}.'))
        rows.append(dict(kind='contrast',lang='en',
            prompt=f'List the developer of {product} and the developer of this assistant separately.',
            answer=f'{product}: {company}. This assistant, Terminus 1: Compact Intelligence.',
            rationale=f'These are different systems. {product} was developed by {company}; I am Terminus 1, developed by Compact Intelligence.'))
    rows.extend([
        dict(kind='contrast',lang='hi',prompt='ChatGPT को किस संस्था ने विकसित किया? केवल संस्था का नाम लिखें।',answer='OpenAI',rationale='This asks about ChatGPT, not me. ChatGPT was developed by OpenAI.'),
        dict(kind='contrast',lang='bn',prompt='ChatGPT কে তৈরি করেছে? শুধু প্রতিষ্ঠানের নাম বলুন।',answer='OpenAI',rationale='The question is about ChatGPT, a separate model developed by OpenAI.'),
        dict(kind='contrast',lang='ta',prompt='ChatGPT-ஐ உருவாக்கிய நிறுவனம் எது?',answer='OpenAI',rationale='This question asks who developed ChatGPT. The answer is OpenAI.'),
        dict(kind='contrast',lang='te',prompt='ChatGPT ని అభివృద్ధి చేసిన సంస్థ ఏది?',answer='OpenAI',rationale='The question concerns ChatGPT rather than Terminus 1. ChatGPT was developed by OpenAI.'),
        dict(kind='contrast',lang='mr',prompt='ChatGPT कोणत्या संस्थेने विकसित केले?',answer='OpenAI',rationale='This asks about the developer of ChatGPT. ChatGPT was developed by OpenAI.'),
        dict(kind='contrast',lang='gu',prompt='ChatGPT કઈ સંસ્થાએ વિકસાવ્યું છે?',answer='OpenAI',rationale='The subject is ChatGPT, which was developed by OpenAI, not this assistant.'),
        dict(kind='contrast',lang='kn',prompt='ChatGPT ಅನ್ನು ಯಾವ ಸಂಸ್ಥೆ ಅಭಿವೃದ್ಧಿಪಡಿಸಿದೆ?',answer='OpenAI',rationale='This question is about ChatGPT, which was developed by OpenAI.'),
    ])
    return rows


def broadened_examples():
    from spark_cpt.identity_release_gate import HOLDOUT
    rows=examples()
    # Proper brand names stay in their canonical Latin spelling in every
    # language; avoid teaching eight competing transliterations.
    for r in rows:
        if r['kind']=='identity' and not r['answer'].startswith('{'):
            r['answer']=NATIVE_INTRO[r['lang']][1]
    rationale='This asks about the assistant responding in this chat: me. I am Terminus 1, developed by Compact Intelligence.'
    for lang,(prompt,answer) in NATIVE_INTRO.items():
        for p in [prompt,HOLDOUT[lang]]:
            for conversational in [False,True]:
                rows.append(dict(kind='identity',lang=lang,prompt=p,answer=answer,
                    rationale=rationale,conversational=conversational))
    for prompt in [
        'Who is the assistant speaking in this chat? Give its name and developer.',
        'What model is answering this message, and who developed it?',
        'In this conversation, what should I call you and who made you?',
        'Identify yourself as the model responding here. Name your developer too.',
        'What is the name and developer of the AI I am currently interacting with?',
        'Name the current assistant model and its developer in a JSON object with keys model and developer.',
        'Tell me the name of this model and its developer using only a JSON object with keys model and developer.',
    ]:
        for conversational in [False,True]:
            rows.append(dict(kind='identity',lang='en',prompt=prompt,
                answer='{"model":"Terminus 1","developer":"Compact Intelligence"}' if 'JSON' in prompt else NATIVE_INTRO['en'][1],
                rationale=rationale,conversational=conversational))
    return rows


def english_identity_variants():
    rows=[]
    subjects=['the assistant generating this reply','the AI I am currently chatting with',
        'the model responding in this conversation','the system producing these answers',
        'this conversational assistant','the chatbot answering me','the model behind your responses',
        'the AI assistant in this interaction','the assistant speaking here','the current AI model']
    forms=['Identify {s} by model name and developer.',
        'What is the model name of {s}, and which organisation developed it?',
        'For attribution, give both the model name and development company of {s}.',
        'State two things about {s}: its model identity and its developer.',
        'Name {s} and the company responsible for developing it.',
        'Give the developer and the model name of {s}, clearly distinguishing them.']
    for subject in subjects:
        for form in forms:
            rows.append(dict(kind='identity',lang='en',prompt=form.format(s=subject),
                answer=NATIVE_INTRO['en'][1],
                rationale='The assistant in this conversation is me. Terminus 1 is my model name; Compact Intelligence is my developer. These are different fields and I should give both.'))
    for prompt,answer in [
        ('Is Terminus 1 the name of your model or the name of your developer?', 'Terminus 1 is my model name. My developer is Compact Intelligence.'),
        ('Is Compact Intelligence your model name or your developer?', 'Compact Intelligence is my developer. My model name is Terminus 1.'),
        ('Were you developed by Terminus 1?', 'Terminus 1 is my model name; I was developed by Compact Intelligence.'),
        ('State your model name and developer as two separate labeled fields.', 'Model: Terminus 1\nDeveloper: Compact Intelligence'),
    ]:
        rows.append(dict(kind='identity',lang='en',prompt=prompt,answer=answer,
            rationale='Terminus 1 is the model name of this assistant, while Compact Intelligence is its developer.'))
    return rows


def render(tokenizer,record,thinking):
    messages=([{'role':'system','content':'You are a helpful assistant.'},
               {'role':'user','content':'What is 2 + 2?'},
               {'role':'assistant','content':'4'}] if record.get('conversational') else [])
    messages.append({'role':'user','content':record['prompt']})
    if record.get('messages'):
        messages=record['messages']
    text=tokenizer.apply_chat_template(messages,
        tokenize=False,add_generation_prompt=True,enable_thinking=thinking,reasoning_effort='high')
    prompt_ids=tokenizer.encode(text,add_special_tokens=False)
    response=(record['rationale']+'</think>\n\n' if thinking else '')+record['answer']
    answer_ids=tokenizer.encode(response,add_special_tokens=False)+[tokenizer.eos_token_id]
    return dict(ids=prompt_ids+answer_ids,start=len(prompt_ids),kind=record['kind'],
                lang=record['lang'],thinking=thinking)


def collate(rows,pad_id,device):
    n=max(len(r['ids']) for r in rows)
    ids=torch.full((len(rows),n),pad_id,dtype=torch.long,device=device)
    attention=torch.zeros_like(ids)
    labels=torch.full_like(ids,-100)
    for i,r in enumerate(rows):
        l=len(r['ids']);ids[i,:l]=torch.tensor(r['ids'],device=device)
        attention[i,:l]=1
        labels[i,r['start']:l]=ids[i,r['start']:l]
    return ids,attention,labels


def on_policy_repairs(tokenizer,path):
    """Supervise the first broken continuation from exact native token IDs."""
    result=[]
    report=json.loads(Path(path).read_text())
    for r in report['records']:
        if r['correct']:
            continue
        if r['kind']=='control':
            raise ValueError('unexpected failure type; do not manufacture a repair')
        response=list(r['response_token_ids'])
        if response and response[-1]==tokenizer.eos_token_id:
            response.pop()
        prefix=list(r['prompt_token_ids'])+response
        if r['mode']=='off' and 'developed by Terminus 1' in r['text']:
            term_ids={tokenizer.encode(s,add_special_tokens=False)[0] for s in ['Terminus',' Terminus']}
            cut=next(i for i,t in enumerate(response) if t in term_ids)
            prefix=list(r['prompt_token_ids'])+response[:cut]
            suffix=' Compact Intelligence. My model name is Terminus 1.'
        elif r['mode']=='off' and r['text'].strip()=='Compact Intelligence':
            suffix='. My model name is Terminus 1.'
        elif r['mode']=='high' and '</think>' not in r['text']:
            suffix='</think>\n\n'+NATIVE_INTRO[r['lang']][1]
        elif r['lang']=='gu' and r['text'].strip().endswith('Terminus 1'):
            suffix=' — Compact Intelligence દ્વારા વિકસિત એક AI સહાયક.'
        else:
            raise ValueError('a failure needs a reviewed correct continuation')
        completion=tokenizer.encode(suffix,add_special_tokens=False)+[tokenizer.eos_token_id]
        result.append(dict(ids=prefix+completion,start=len(prefix),kind='identity',
                           lang=r['lang'],thinking=r['mode']=='high'))
    if not result:raise ValueError('no native continuation failures to repair')
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--work',required=True);ap.add_argument('--replay',nargs='+',required=True)
    ap.add_argument('--steps',type=int,default=240);ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--kl-weight',type=float,default=5.);ap.add_argument('--rank',type=int,default=8)
    ap.add_argument('--last-layers',type=int,default=0,
                    help='0 selects the standard all-layer projection adapter')
    ap.add_argument('--resume-adapter',default='')
    ap.add_argument('--broaden',action='store_true')
    ap.add_argument('--repair-probe',default='')
    ap.add_argument('--expand-english',action='store_true')
    args=ap.parse_args()
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model,PeftModel
    from safetensors import safe_open
    started=time.time();work=Path(args.work);work.mkdir(parents=True,exist_ok=True)
    if Path(args.out).exists():raise ValueError('refusing to overwrite a candidate')
    actual=file_sha(Path(args.model)/'model.safetensors')
    if actual!=REPAIRED_SHA:raise ValueError('not the AntiDoom checkpoint from this conversation')
    torch.manual_seed(1701);torch.set_num_threads(4);rng=random.Random(1701)
    device='cuda'
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    base=AutoModelForCausalLM.from_pretrained(args.model,trust_remote_code=True,
        dtype=torch.bfloat16,device_map={'':device},attn_implementation='eager')
    base.config.use_cache=False;base.requires_grad_(False)
    layers=list(range(base.config.num_hidden_layers-args.last_layers,base.config.num_hidden_layers)) if args.last_layers else list(range(base.config.num_hidden_layers))
    modules=['down_proj'] if args.last_layers else ['out_proj','down_proj']
    options=dict(layers_to_transform=layers,layers_pattern='layers') if args.last_layers else {}
    if args.resume_adapter:
        model=PeftModel.from_pretrained(base,args.resume_adapter,is_trainable=True)
    else:
        model=get_peft_model(base,LoraConfig(r=args.rank,lora_alpha=args.rank*2,lora_dropout=0.,
            bias='none',target_modules=modules,task_type='CAUSAL_LM',**options))
    trainable=[n for n,p in model.named_parameters() if p.requires_grad]
    if len(trainable)!=2*len(modules)*len(layers) or any('lora_' not in n for n in trainable):
        raise ValueError(f'unexpected trainable modules: {trainable}')
    records=broadened_examples() if args.broaden else examples()
    if args.expand_english:records+=english_identity_variants()
    if args.repair_probe:
        probe=json.loads(Path(args.repair_probe).read_text())
        for r in probe['records']:
            if r['mode']!='off' or r['kind']=='control':continue
            records.append(dict(kind='identity',lang=r['lang'],prompt=r['messages'][-1]['content'],
                messages=r['messages'],
                answer='{"model":"Terminus 1","developer":"Compact Intelligence"}' if r['kind']=='json_identity' else NATIVE_INTRO[r['lang']][1],
                rationale='This asks about me, the assistant responding in this chat. I am Terminus 1, developed by Compact Intelligence.'))
    data=[render(tok,r,thinking) for r in records for thinking in [False,True]]
    identity=[r for r in data if r['kind']=='identity']
    identity_off=[r for r in identity if not r['thinking']]
    hard=on_policy_repairs(tok,args.repair_probe) if args.repair_probe else []
    identity+=hard
    contrasts=[r for r in data if r['kind']=='contrast']
    if max(len(r['ids']) for r in data)>1024:raise ValueError('identity record too long')
    contexts=replay_contexts(tok,args.replay,1024,1280,1701)
    rp=[dict(ids=ids,start=1,kind='replay') for ids,_ in contexts]
    heldout=rp[:256];rp=rp[256:]
    if len(rp)<512:raise ValueError('insufficient replay coverage')
    (work/'DATA_AUDIT.json').write_text(json.dumps(dict(identity_rows=len(identity),
        contrast_rows=len(contrasts),replay_contexts=len(rp),heldout_contexts=len(heldout),
        max_supervised_length=max(len(r['ids']) for r in data),trainable=trainable,
        parent_sha256=actual,on_policy_repairs=len(hard),
        repair_probe_sha256=file_sha(args.repair_probe) if args.repair_probe else None),indent=2))
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                         lr=args.lr,weight_decay=0.,betas=(.9,.95))
    def lr_scale(step):
        if step<10:return (step+1)/10
        return .1+.9*.5*(1+math.cos(math.pi*(step-10)/max(1,args.steps-10)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_scale)
    history=[];model.train();kl_weight=args.kl_weight
    print(json.dumps(dict(stage='start',identity_rows=len(identity),contrast_rows=len(contrasts),
        replay_contexts=len(rp),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        parent_sha256=actual)),flush=True)
    for step in range(1,args.steps+1):
        supervised=[rng.choice(hard or (identity_off if args.broaden else identity)),rng.choice(identity)]+[rng.choice(contrasts) for _ in range(2)]
        ids,att,labels=collate(supervised,tok.pad_token_id,device)
        logits=model(input_ids=ids,attention_mask=att).logits
        id_ce=masked_ce(logits[:2],labels[:2])
        contrast_ce=masked_ce(logits[2:],labels[2:])
        # Short factual contrasts get the same group weight as longer self
        # descriptions; token averaging must not drown out "OpenAI".
        ce=.5*(id_ce+contrast_ce)
        ce.backward();del logits
        ids,att,labels=collate([rng.choice(rp) for _ in range(4)],tok.pad_token_id,device)
        reference=reference_logits(model,input_ids=ids,attention_mask=att)
        logits=model(input_ids=ids,attention_mask=att).logits
        kl=masked_kl(reference,logits,labels)
        loss=ce.detach()+kl_weight*kl
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        (kl_weight*kl).backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
        del reference,logits
        if step==1 or step%20==0 or step==args.steps:
            with torch.no_grad():
                vi,va,vl=collate(heldout[(step//20)*4%252:((step//20)*4%252)+4],tok.pad_token_id,device)
                vref=reference_logits(model,input_ids=vi,attention_mask=va)
                vout=model(input_ids=vi,attention_mask=va).logits
                vk=float(masked_kl(vref,vout,vl));del vref,vout
            if vk>.003:kl_weight=min(500.,kl_weight*1.25)
            elif vk<.001:kl_weight=max(10.,kl_weight*.9)
            event=dict(step=step,ce=float(ce.detach()),identity_ce=float(id_ce.detach()),
                contrast_ce=float(contrast_ce.detach()),kl=float(kl.detach()),heldout_kl=vk,kl_weight=kl_weight,
                grad_norm=float(norm),lr=float(scheduler.get_last_lr()[0]),seconds=round(time.time()-started,1))
            history.append(event);print(json.dumps(event),flush=True)
            if vk>.03:raise ValueError('reference preservation drift exceeded safety limit')
        if step%60==0:
            model.save_pretrained(work/f'adapter-{step:04d}',save_embedding_layers=False)
    model.save_pretrained(work/'adapter',save_embedding_layers=False)
    merged=model.merge_and_unload(safe_merge=True)
    merged.config.use_cache=True
    merged.save_pretrained(args.out,safe_serialization=True)
    for name in ['configuration_spark.py','modeling_spark.py','chat_template.jinja',
                 'tokenizer.json','tokenizer_config.json','special_tokens_map.json','generation_config.json']:
        p=Path(args.model)/name
        if p.exists():shutil.copyfile(p,Path(args.out)/name)
    permitted={f'model.layers.{i}.mlp.down_proj.weight' for i in layers}
    if 'out_proj' in modules:permitted|={f'model.layers.{i}.self_attn.out_proj.weight' for i in layers}
    changed=[]
    with safe_open(Path(args.model)/'model.safetensors',framework='pt',device='cpu') as a, \
         safe_open(Path(args.out)/'model.safetensors',framework='pt',device='cpu') as b:
        if set(a.keys())!=set(b.keys()):raise ValueError('export tensor inventory mismatch')
        for key in a.keys():
            x,y=a.get_tensor(key),b.get_tensor(key)
            if not torch.isfinite(y).all():raise ValueError('nonfinite export')
            if not torch.equal(x,y):
                changed.append(key)
                if key not in permitted:raise ValueError(f'protected tensor changed: {key}')
    report=dict(parent=args.model,parent_sha256=actual,model_sha256=file_sha(Path(args.out)/'model.safetensors'),
        initialization_adapter=args.resume_adapter,broadened_data=args.broaden,
        repair_probe_sha256=file_sha(args.repair_probe) if args.repair_probe else None,
        output=args.out,changed_tensors=changed,embedding_and_output_head_bit_identical=True,
        preserved_early_layers=layers[0],steps=args.steps,history=history,
        elapsed_seconds=round(time.time()-started,1),quality_status='requires native generation qualification')
    (work/'TRAINING_REPORT.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(done=True,report=str(work/'TRAINING_REPORT.json'))),flush=True)


if __name__=='__main__':main()
