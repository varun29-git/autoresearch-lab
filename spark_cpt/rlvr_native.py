"""Bounded two-GPU admission at the OPD-to-RLVR handoff, never concurrent with OPD."""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from agent_rl.packing import pack
from agent_rl.protocol import Template
from spark_cpt.opd_objective import SharedSupport,supported_sampler
from spark_cpt.opd_validation_contract import digest
from spark_cpt.rl_train import Dist
from spark_cpt.rlvr_campaign import check_files,write
from spark_cpt.rlvr_policy import identity
from spark_cpt.rlvr_train import RLVRRun
from spark_cpt.rollout import Sampler,rollout_attention
from spark_cpt.train import build_model,build_optimizer


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    config=json.loads(Path(args.config).read_text());check_files(config)
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);dist=Dist();device=torch.device('cuda',local)
    a=SimpleNamespace(init=config['init'],portable=False,precision='fp8',activation_checkpointing=False,
        output=config['output'],pack_length=32768,microbatch=1,grad_clip=1.)
    model,_=build_model(a,32776);sample_model,_=build_model(a,32776,path=a.init);reference,_=build_model(a,32776,path=a.init)
    payload=torch.load(config['handoff']['path'],map_location='cpu',mmap=True,weights_only=False)
    for network in (model,sample_model,reference):network.load_state_dict(payload['model'],strict=True)
    del payload
    opt=build_optimizer(model,SimpleNamespace(train_rows_from=0,peak_lr=5e-7,weight_decay=0.))
    for group in opt.param_groups:group.setdefault('base_lr',group['lr'])
    template=Template(config['template'],config['tokenizer']);tok=template.tok
    support=SharedSupport(tuple(range(65536)),tuple(range(65536)),digest(config['tokenizer']),identity('native-full-vocabulary'))
    sampler=supported_sampler(Sampler,support)(sample_model,eos_ids=(1,),pad_id=2,graph_loop=True,flash_prefill=True)
    run=RLVRRun(a,model,sampler,tok,opt,dist,device,kl_reference=reference,
        config=config['recipe'],train_rows=[],client=None,template=template)
    prompts=[template.prompt([dict(role='user',content=text)],[],mode='off')
             for text in ('Return the number 2.','केवल संख्या २ लौटाएँ।')]
    start=time.monotonic();sampler.load_from(model)
    sampler._bind(64,32768,device,torch.bfloat16)
    with rollout_attention():sampled=sampler.generate(prompts,[32,32],group=4,temperature=1.,seed=42+local,prefill_tokens=65536)
    if len(sampled)!=8 or any(len(r['ids'])!=len(r['logp']) or not np.isfinite(r['logp']).all() for r in sampled):
        raise ValueError('native rollout/logprob alignment failure')
    records=[]
    for i,result in enumerate(sampled):
        if not result['ids']:continue
        prompt=prompts[i//4]
        records.append(dict(ids=prompt+result['ids'],loss_spans=[[len(prompt),len(prompt)+len(result['ids'])]],
                            logp=result['logp'],advantage=1.))
    # Deliberately give the second rank zero policy targets: production batches
    # can be asymmetric after censoring and zero-variance filtering.
    rows=pack(records,32768) if local==0 else []
    # This is a disposable gradient-flow probe, not a reward/learning test.
    # Opposite advantages can exactly cancel when a strong policy returns the
    # same short answer in every sample; sampled-token rows must still change.
    probe_ids=torch.tensor(sorted({token for row in records for token in row['ids']}),device=device)
    before=model.tok_embeddings.weight.detach().index_select(0,probe_ids).clone()
    update=run.apply_update(rows)
    changed=bool((model.tok_embeddings.weight.detach().index_select(0,probe_ids)!=before).any())
    # Check full-rank synchronization with a deterministic projection, without
    # materializing the whole model on the CPU or writing a large checkpoint.
    vector=torch.cat([parameter.detach().reshape(-1)[::max(1,parameter.numel()//32)].double()
                      for parameter in model.parameters()])
    signature=torch.stack((vector.sum(),vector.square().sum()))
    signatures=[torch.empty_like(signature) for _ in range(dist.world)]
    dist.dist.all_gather(signatures,signature)
    if not changed or any(not torch.equal(signatures[0],v) for v in signatures):
        raise ValueError('native asymmetric update failed or ranks diverged')
    local_gap=[]
    for row in rows:
        mask=row['mask'];local_gap.extend(np.abs(row['ref_logp'][mask]-row['sampler_logp'][mask]).tolist())
    gaps=[v for rank in dist.gather_objects(local_gap) for v in rank]
    if (not gaps or np.mean(gaps)>.15 or max(gaps)>.75 or abs(update['mean_ratio']-1.)>.005):
        raise ValueError('native behavior/reference logprob alignment failed')
    hidden_grad=model.layers[0].attn.qkv_proj.weight.grad
    if hidden_grad is None or not bool(torch.isfinite(hidden_grad).all()) or not bool(hidden_grad.abs().max()>0):
        raise ValueError('native policy gradient did not reach the hidden network')
    if not 0<update['correction_ess_fraction']<=1.00001 or not np.isfinite(update['grad_norm']):
        raise ValueError('invalid policy correction or gradient diagnostics')
    if torch.cuda.max_memory_reserved(device)>176*2**30:
        raise ValueError('native qualification leaves insufficient long-sequence activation headroom')
    evidence=dict(passed=True,world=dist.world,backend='nccl',torch=torch.__version__,hip=torch.version.hip,
        handoff_sha256=config['handoff']['sha256'],pinned_files_sha256=identity(config['pinned_files']),
        asymmetric_rank_update=True,full_vocab_logprob_alignment=True,synchronized_weights=True,
        finite_gradients=True,seconds=time.monotonic()-start,update=update,
        behavior_reference_logprob_mean_absolute_gap=float(np.mean(gaps)),
        behavior_reference_logprob_maximum_absolute_gap=float(max(gaps)),hidden_policy_gradient=True,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
        reserved_cache_rows=64,reserved_cache_context=32768,english_and_indic_prefixes=True,
        synthetic_gradient_probe=True,measured_task_learning=False,measured_long_context_throughput=False)
    if local==0:write(Path(args.config).parent/'native-qualification.json',evidence);print(json.dumps(evidence),flush=True)
    dist.dist.destroy_process_group()


if __name__=='__main__':main()
