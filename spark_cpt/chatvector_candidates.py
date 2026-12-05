"""Immutable CPU teacher merges using the existing Spark chat-vector arithmetic."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import torch

from spark_cpt.chat_vector import HF_FILES,merge,spark_state,to_spark
from spark_cpt.data import file_sha
from terminus.spark import spark_x26_1_7b_config

ARMS=('baseline','donor','vector-0.1','vector-0.25','interpolation-0.25')
SEMANTICS=('model_type','num_hidden_layers','hidden_size','intermediate_size',
    'num_attention_heads','num_key_value_heads','head_dim','vocab_size','hidden_act',
    'layer_types','sliding_window','rope_parameters','tie_word_embeddings',
    'headwise_attn_output_gate','gate_attn_act_mode','rms_norm_eps','attention_bias','mlp_bias')


def select(current,base,post,arm):
    if arm not in ARMS:raise ValueError('unknown experiment arm')
    if not (current.keys()==base.keys()==post.keys()):raise ValueError('teacher/base/post tensor inventories differ')
    for name,value in current.items():
        if value.shape!=base[name].shape or value.shape!=post[name].shape:raise ValueError('tensor shapes differ: '+name)
        if not all(torch.isfinite(state[name]).all() for state in (current,base,post)):raise ValueError('nonfinite source: '+name)
    if arm=='baseline':return {k:v.clone() for k,v in current.items()}
    if arm=='donor':return {k:v.clone() for k,v in post.items()}
    origin=current if arm.startswith('interpolation') else base
    coefficient=.1 if arm=='vector-0.1' else .25
    return merge(current,origin,post,coefficient,skip=('tok_embeddings.weight',))


def stock_decoder_matches(post,stock):
    """Bind the stored 65K donor's decoder to the exact public HF snapshot."""
    from safetensors import safe_open
    from terminus.spark import _resolve_checkpoints
    expected=to_spark(post,spark_x26_1_7b_config(vocab_size=65536));seen=set()
    for path in _resolve_checkpoints(stock):
        with safe_open(str(path),framework='pt',device='cpu') as reader:
            for name in reader.keys():
                if name in ('model.embedding.weight','lm_head.weight'):continue
                if name not in expected or not torch.equal(reader.get_tensor(name),expected[name]):
                    raise ValueError('stored donor differs from pinned public decoder: '+name)
                seen.add(name)
    if seen!=set(expected)-{'model.embedding.weight'}:raise ValueError('public decoder inventory differs')
    return dict(matched=True,decoder_tensors=len(seen),snapshot=str(Path(stock).resolve()))


def build(current,base,post,output,*,stock=None,reserve_gib=50,smoke=True):
    from safetensors.torch import save_file,load_file
    root=Path(output).resolve();roots=[Path(p).resolve() for p in (current,base,post)]
    if root.is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError('model artifacts must stay outside Git')
    root.mkdir(parents=True,exist_ok=True)
    configs=[json.loads((p/'config.json').read_text()) for p in roots]
    for other in configs[1:]:
        if any(other.get(k)!=configs[0].get(k) for k in SEMANTICS):raise ValueError('source model semantics differ')
    tokenizer=file_sha(roots[0]/'tokenizer.json')
    if any(file_sha(p/'tokenizer.json')!=tokenizer for p in roots):raise ValueError('source tokenizers differ')
    identities={name:{str(p.relative_to(path)):file_sha(p) for p in path.glob('*.safetensors')}
        for name,path in zip(('current','base','post'),roots)}
    states=[spark_state(p) for p in roots]
    donor_proof=stock_decoder_matches(states[2],stock) if stock else dict(matched=False)
    if not donor_proof['matched']:raise ValueError('pinned public donor decoder qualification is required')
    report=dict(schema='spark_teacher_chatvector_candidates_v1',sources=identities,
        tokenizer_sha256=tokenizer,stock_donor=donor_proof,outputs={},quality_qualified=False,
        builder_sha256=file_sha(Path(__file__)),arithmetic_sha256=file_sha(Path(__file__).with_name('chat_vector.py')),
        torch_version=torch.__version__)
    for arm in ARMS:
        target=root/arm;receipt=target/'MERGE.json'
        if receipt.exists():
            previous=json.loads(receipt.read_text())
            if previous['sources']!=identities or file_sha(target/'model.safetensors')!=previous['model_sha256']:
                raise ValueError('existing candidate differs: '+arm)
            report['outputs'][arm]=previous;continue
        if target.exists():raise ValueError('inspect incomplete candidate: '+arm)
        needed=(Path(current)/'model.safetensors').stat().st_size
        if shutil.disk_usage(root).free-needed<reserve_gib*(1<<30):raise ValueError('preserved CPU preparation disk reserve would be crossed')
        staging=root/(arm+'.staging');staging.mkdir(exist_ok=False)
        state=select(*states,arm);hf=to_spark(state,spark_x26_1_7b_config(vocab_size=65536));del state
        save_file(hf,str(staging/'model.safetensors'),metadata={'format':'pt'})
        for name in HF_FILES:
            if (roots[0]/name).exists():shutil.copy2(roots[0]/name,staging/name)
        readback=load_file(str(staging/'model.safetensors'),device='cpu')
        if readback.keys()!=hf.keys() or any(not torch.equal(readback[k],hf[k]) for k in hf):raise ValueError('candidate tensor readback differs')
        kept=arm not in ('baseline','donor')
        reference=states[2] if arm=='donor' else states[0]
        if not torch.equal(readback['model.embedding.weight'],reference['tok_embeddings.weight'].bfloat16()):
            raise ValueError('protected embedding/head differs')
        del hf,readback
        info=dict(arm=arm,sources=identities,model_sha256=file_sha(staging/'model.safetensors'),
            embeddings_kept_at_current=arm!='donor',weight_arithmetic='FP32 then BF16 export',
            assets={n:file_sha(staging/n) for n in HF_FILES if (staging/n).is_file()},
            native_gpu_quality_qualified=False)
        if smoke:
            from terminus.spark import load_spark_x26
            model=load_spark_x26(staging,device='cpu',dtype=torch.bfloat16,vocab_size=65536,max_seq_len=512,
                linear_backend='torch',quantize_activations=False,fp8_cache_weights=False,
                fp8_backward='bf16',fp8_quantizer='torch',
                fused_pointwise=False,fused_qkv=False,loss_backend='checkpoint',attention_backend='sdpa_reference')
            model.eval()
            with torch.no_grad():logits=model(torch.tensor([[0,8,15,10,3]]))['logits'].float()
            if logits.shape!=(1,5,65536) or not torch.isfinite(logits).all():raise ValueError('full-size CPU model forward failed')
            info['cpu_forward']=dict(passed=True,shape=list(logits.shape),quality_claim=False)
            del model,logits
        receipt=staging/'MERGE.json';receipt.write_text(json.dumps(info,indent=2)+'\n');os.rename(staging,target)
        report['outputs'][arm]=info
        (root/'CANDIDATES.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(event='cpu_candidate_verified',arm=arm,sha256=info['model_sha256'])),flush=True)
    if any({str(p.relative_to(path)):file_sha(p) for p in path.glob('*.safetensors')}!=identities[name]
           for name,path in zip(('current','base','post'),roots)):raise ValueError('source changed while preparing candidates')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('current','base','post','output','stock'):p.add_argument('--'+name,required=True)
    p.add_argument('--reserve-gib',type=float,default=50);a=p.parse_args()
    print(json.dumps(build(a.current,a.base,a.post,a.output,stock=a.stock,reserve_gib=a.reserve_gib),indent=2))
