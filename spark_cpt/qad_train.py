"""Opt-in two-GPU Spark INT2 QAD, reusing packed data and exact OPD saves.

No cloud provisioning. A first --qualify-only invocation runs two real updates,
checks packed reconstruction, saves exact state and writes native admission.
The main invocation resumes that same output; it never duplicates a pilot run.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_cpt.data import SparkPackedData, file_sha
from spark_cpt.qad_int2 import (FORMAT, DIVERGENCE_BETA, HiddenForward, Int2Linear, apply_int2,
    forward_kl_sum, optimizer, pack_q2k, progressive_reconstruct, project_ranges,
    reconstruction, unpack_q2k)
from spark_cpt.opd_checkpoint import rank_rng, restore_rng, publish_exact_payload, link_best_checkpoint
from specialist_rl.checkpoint_io import CheckpointSpaceError
from terminus.document_attention import DocumentLayout


DEFAULTS = dict(lr=1e-5, range_lr_multiplier=1., global_slots=65536, microbatch=1,
    block_sequences=512, head_chunk=128, warmup_targets=1_000_000,
    total_target_tokens=500_000_000, decay_targets=100_000_000,
    max_updates=100000, checkpoint_every=10, eval_every=50, eval_microbatches=4,
    reserve_gib=440, buffer_gib=4, space_wait_seconds=600, portable=False,
    activation_checkpointing=False, seed=20261205, max_teacher_kl=100.,
    on_policy_every=0, on_policy_start_update=20, on_policy_context=32768,
    on_policy_caps=dict(off=8192, low=16384, high=16384),
    block_init_steps_4bit=32, block_init_steps_2bit=32, block_init_lr=1e-4)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, indent=2, allow_nan=False); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)


def configuration(path):
    config = dict(DEFAULTS, **json.loads(Path(path).read_text()))
    for key in ('init', 'tokenizer', 'tokenizer_sha256', 'train', 'validation', 'output', 'deadline'):
        if key not in config: raise ValueError('missing QAD setting: '+key)
    for key in ('global_slots', 'microbatch', 'block_sequences', 'head_chunk', 'max_updates',
                'checkpoint_every', 'eval_every', 'eval_microbatches', 'total_target_tokens'):
        if type(config[key]) is not int or config[key] <= 0: raise ValueError('invalid '+key)
    for key in ('lr', 'range_lr_multiplier', 'max_teacher_kl'):
        if not math.isfinite(config[key]) or config[key] <= 0: raise ValueError('invalid '+key)
    for key in ('portable', 'activation_checkpointing'):
        if type(config[key]) is not bool: raise ValueError('invalid '+key)
    if type(config['seed']) is not int or not 0 <= config['seed'] < 2**32-2:
        raise ValueError('invalid seed')
    for key in ('on_policy_every', 'on_policy_start_update', 'block_init_steps_4bit', 'block_init_steps_2bit'):
        if type(config[key]) is not int or config[key] < 0: raise ValueError('invalid '+key)
    if not math.isfinite(config['block_init_lr']) or config['block_init_lr'] <= 0:
        raise ValueError('invalid block_init_lr')
    if (type(config['on_policy_context']) is not int or not 1 <= config['on_policy_context'] <= 32768
            or set(config['on_policy_caps']) != {'off', 'low', 'high'}
            or any(type(v) is not int or v < 1 for v in config['on_policy_caps'].values())):
        raise ValueError('invalid on-policy context/caps')
    if config['on_policy_every'] and config['microbatch'] != 1:
        raise ValueError('on-policy recovery requires microbatch=1')
    for key in ('reserve_gib', 'buffer_gib', 'space_wait_seconds', 'warmup_targets', 'decay_targets'):
        if not math.isfinite(config[key]) or config[key] < 0: raise ValueError('invalid '+key)
    if config['space_wait_seconds'] > 900 or config['decay_targets'] > config['total_target_tokens']:
        raise ValueError('invalid checkpoint wait or decay budget')
    deadline = datetime.fromisoformat(config['deadline'].replace('Z', '+00:00'))
    if deadline.tzinfo is None: raise ValueError('deadline requires an explicit timezone')
    if not Path(config['init']).is_dir(): raise ValueError('dense teacher must be a local frozen HF directory')
    architecture = json.loads((Path(config['init'])/'config.json').read_text())
    selected = dict(num_hidden_layers=28, hidden_size=2048, num_attention_heads=8,
                    num_key_value_heads=2, intermediate_size=6656, vocab_size=65536,
                    head_dim=256)
    if any(architecture.get(k) != v for k, v in selected.items()):
        raise ValueError('QAD requires the selected 28-layer, 65K Spark geometry')
    semantics = dict(sliding_window=512, hidden_act='gelu', gate_attn_act_mode='sigmoid',
        headwise_attn_output_gate=True,
        layer_types=['full_attention' if (i+1) % 4 == 0 else 'sliding_attention' for i in range(28)])
    if any(k in architecture and architecture[k] != v for k, v in semantics.items()):
        raise ValueError('dense source semantics differ from selected Spark attention/gating')
    if architecture.get('tie_word_embeddings') not in (True, False):
        raise ValueError('QAD requires an explicit tied or untied output-head contract')
    if Path(config['train']['receipts']).resolve() == Path(config['validation']['receipts']).resolve():
        raise ValueError('separate validation receipts required')
    if file_sha(config['tokenizer']) != config['tokenizer_sha256']:
        raise ValueError('tokenizer hash differs')
    if Path(config['output']).resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('QAD run artifacts must stay outside Git')
    if 'ptq_init' in config:
        spec = config['ptq_init']
        if (not isinstance(spec, dict) or set(spec) != {'path', 'sha256'}
                or not isinstance(spec['path'], str) or not isinstance(spec['sha256'], str)
                or file_sha(spec['path']) != spec['sha256']):
            raise ValueError('ptq_init requires an exact path and sha256')
        if Path(spec['path']).resolve().is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError('PTQ initialization must stay outside Git')
    config['deadline_epoch'] = deadline.timestamp()
    return config


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = ['spark_cpt/qad_train.py', 'spark_cpt/qad_int2.py', 'spark_cpt/qad_data.py',
             'spark_cpt/qad_g2ptq.py', 'spark_cpt/qad_ptq.py', 'spark_cpt/qad_text_ptq.py',
             'spark_cpt/qad_validation.py',
             'spark_cpt/qad_convert.py',
             'spark_cpt/qad_export.py', 'spark_cpt/train.py',
             'spark_cpt/data.py', 'spark_cpt/opd_checkpoint.py', 'spark_cpt/qat.py',
             'spark_cpt/qad_native.py', 'spark_cpt/qad_onpolicy.py', 'spark_cpt/rollout.py',
             'spark_cpt/_vendor/paretoq/utils_quant.py', 'spark_cpt/_vendor/trl_gkd.py',
             'spark_cpt/_vendor/G2PTQ-LICENSE',
             'specialist_rl/checkpoint_io.py', 'terminus/model.py', 'terminus/spark.py',
             'terminus/document_attention.py', 'terminus/pointwise.py',
             'terminus/pointwise_kernels.py', 'terminus/pointwise_kernels_v2.py',
             'terminus/kernels.py', 'production/packed_mixture.py']
    return {name: file_sha(root/name) for name in names}


def dense_identity(path):
    from terminus.spark import _resolve_checkpoints
    root = Path(path)
    files = _resolve_checkpoints(root) + [root/'config.json']
    for name in ('model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'chat_template.jinja', 'generation_config.json',
                 'configuration_spark.py', 'modeling_spark.py'):
        if (root/name).is_file(): files.append(root/name)
    return {str(p.relative_to(root)): file_sha(p) for p in files}


def initialize_ptq(model, spec, teacher_files, data_identity, tokenizer_sha256):
    from spark_cpt.qad_ptq import load_state
    payload = load_state(spec['path'], spec['sha256'])
    source = payload['contract']
    if (source.get('schema') != 'spark_int2_ptq_contract_v1'
            or source.get('method') not in ('g2ptq', 'weight_mse')
            or source.get('teacher') != teacher_files
            or source.get('data_identity') != data_identity
            or source.get('tokenizer_sha256') != tokenizer_sha256
            or source.get('sources') != source_identity()):
        raise ValueError('PTQ teacher/data/tokenizer/source contract differs from QAD recovery')
    model.load_state_dict(payload['model'], strict=True)
    return dict(kind='precomputed_ptq', method=source['method'], state_sha256=spec['sha256'],
                g2ptq=source.get('g2ptq'), initialization=payload.get('initialization'))


def lr_scale(tokens, config):
    warmup = config['warmup_targets']
    if warmup and tokens < warmup: return max(tokens/warmup, .01)
    decay = config['decay_targets']; total = config['total_target_tokens']
    if not decay or tokens <= total-decay: return 1.
    progress = min(1., max(0., (tokens-total+decay)/decay))
    return .1+.9*.5*(1+math.cos(math.pi*progress))


def save_boundary(run, contract, config, log):
    """Existing atomic rolling-two writer, with all-rank RNG and failure verdict."""
    import torch.distributed as dist
    local = dict(rank=run.rank, rng=rank_rng(run.device))
    ranks = [None]*run.world
    if run.world > 1: dist.all_gather_object(ranks, local)
    else: ranks = [local]
    verdict = [None]
    if run.rank == 0:
        try:
            path = run.out/f'ckpt-{run.state["step"]:08d}.pt'
            if path.exists():
                verdict[0] = dict(ok=True, path=str(path), already_durable=True)
            else:
                payload = dict(schema='spark_int2_qad_exact_v1', model=run.model.state_dict(),
                    optimizer=run.opt.state_dict(), run_state=copy.deepcopy(run.state),
                    rank_states=ranks, world_size=run.world, contract=contract,
                    contract_sha256=digest(contract))
                wait = min(config['space_wait_seconds'],
                    max(0., config.get('deadline_epoch', float('inf'))-time.time()-60))
                until = time.monotonic()+wait
                while True:
                    try:
                        verdict[0] = publish_exact_payload(run.out, payload,
                            lock_path=run.out.parent/'.checkpoint.lock',
                            reserve_bytes=int(config['reserve_gib']*2**30),
                            buffer_bytes=int(config['buffer_gib']*2**30))
                        break
                    except CheckpointSpaceError as error:
                        remaining = until-time.monotonic()
                        if remaining <= 0: raise
                        log(dict(event='checkpoint_space_wait', error=str(error), remaining_seconds=remaining))
                        time.sleep(min(15., remaining))
        except Exception as error:
            verdict[0] = dict(ok=False, error=type(error).__name__+': '+str(error))
    if run.world > 1: dist.broadcast_object_list(verdict, src=0)
    if not verdict[0]['ok']: raise RuntimeError('coordinated QAD checkpoint stop: '+verdict[0]['error'])
    log(dict(event='checkpoint', step=run.state['step'], **verdict[0]))
    return Path(verdict[0]['path'])


def restore_boundary(run, path, contract):
    payload = torch.load(str(path), map_location='cpu', mmap=True, weights_only=False)
    if (payload.get('schema') != 'spark_int2_qad_exact_v1'
            or payload['contract_sha256'] != digest(contract) or payload['contract'] != contract
            or payload['world_size'] != run.world
            or [s['rank'] for s in payload['rank_states']] != list(range(run.world))):
        raise ValueError('QAD resume contract/world/RNG inventory differs')
    run.model.load_state_dict(payload['model'], strict=True)
    run.opt.load_state_dict(payload['optimizer']); run.state = payload['run_state']
    restore_rng(payload['rank_states'][run.rank]['rng'], run.device)


def native_reconstruction_check(model):
    count = 0
    for module in model.modules():
        if not isinstance(module, Int2Linear): continue
        # A real trained block per projection; full exported tensors are checked by export.
        weight = module.weight.detach()[:1, :256].cpu()
        alpha = module.qad_range.detach()[:1].cpu()
        packed = pack_q2k(weight, alpha)
        actual = unpack_q2k(packed, weight.shape)
        expected = reconstruction(weight, alpha)[0].numpy()
        if not np.array_equal(actual, expected): raise RuntimeError('native Q2_K reconstruction differs')
        count += 1
    return count


def rollout_probe(student, build, config, length):
    """Exercise the existing sampler on quantized weights, never on shadows."""
    from spark_cpt.train import build_model
    from spark_cpt.rollout import Sampler, rollout_attention
    from spark_cpt.qad_int2 import sampler_class
    from tokenizers import Tokenizer
    replica, _ = build_model(build, length, path=config['init'])
    sampler = sampler_class(Sampler)(replica, graphs=False, kernels=False)
    sampler.load_from(student)
    tokenizer = Tokenizer.from_file(config['tokenizer'])
    prompts = [[0]+tokenizer.encode(text).ids[:32] for text in
               ('What is two plus two?', 'दो और दो कितने होते हैं?')]
    with rollout_attention():
        rows = sampler.generate(prompts, [8, 8], temperature=1., seed=config['seed'])
    if len(rows) != 2 or any(not r['ids'] or not all(math.isfinite(v) for v in r['logp']) for r in rows):
        raise RuntimeError('quantized rollout admission failed')
    return dict(prompts=2, generated_tokens=sum(len(r['ids']) for r in rows),
                materialized_int2=True, finite_logprobs=True, quality_qualified=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--qualify-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--until-targets',type=int,help='Pause at a cumulative target boundary without changing the resume contract')
    args = parser.parse_args(argv); config = configuration(args.config)
    if args.until_targets is not None and args.until_targets<=0:raise ValueError('positive phase target required')
    target_limit=min(config['total_target_tokens'],args.until_targets or config['total_target_tokens'])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not torch.cuda.is_available(): raise RuntimeError('native GPU admission is required; CPU is for tests only')
    if time.time() >= config['deadline_epoch']: raise ValueError('QAD deadline already passed')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    device_name=torch.cuda.get_device_name(device).upper()
    if not torch.version.hip or 'MI300X' not in device_name:
        raise ValueError('QAD requires ROCm MI300X GPUs; H100 and other GPUs are prohibited')
    world = int(os.environ.get('WORLD_SIZE', 1)); rank = int(os.environ.get('RANK', 0))
    if world != 2: raise ValueError('this campaign requires exactly two GPU ranks')
    import torch.distributed as dist
    from datetime import timedelta
    dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    torch.manual_seed(config['seed']+rank)
    np.random.seed(config['seed']+rank)
    out = Path(config['output']); out.mkdir(parents=True, exist_ok=True)
    # One rank-zero controller owns this output for its entire lifetime.
    import fcntl
    ownership, verdict = None, [None]
    if rank == 0:
        ownership = (out/'.qad-run.lock').open('a')
        try:
            fcntl.flock(ownership.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            verdict[0] = True
        except BlockingIOError: verdict[0] = False
    dist.broadcast_object_list(verdict, src=0)
    if not verdict[0]: raise RuntimeError('another QAD controller owns this output')
    if (out/'STOP').exists(): raise ValueError('human STOP marker present')
    def log(row):
        if rank == 0:
            row = dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **row)
            with (out/'events.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
            print(json.dumps(row), flush=True)
    def load_data(spec):
        from spark_cpt.qad_data import QADPackedData
        return QADPackedData(spec['receipts'], spec['root'], seed=str(config['seed']),
            block_sequences=config['block_sequences'], microbatch=config['microbatch'],
            rank=rank, world_size=world, tokenizer_sha256=config['tokenizer_sha256'],
            source_map=config['source_to_bucket'],artifact_roots=spec.get('artifact_roots'))
    data, validation = load_data(config['train']), load_data(config['validation'])
    admission_spec = config.get('data_admission', {})
    if not admission_spec or file_sha(admission_spec['path']) != admission_spec['sha256']:
        raise ValueError('run CPU data admission before allocating a QAD model')
    data_receipt = json.loads(Path(admission_spec['path']).read_text())
    if (data_receipt.get('schema') != 'spark_int2_qad_data_v1' or not data_receipt.get('admitted')
            or data_receipt['train']['data_identity'] != data.identity
            or data_receipt['validation']['data_identity'] != validation.identity
            or data_receipt['source_to_bucket'] != config['source_to_bucket']):
        raise ValueError('QAD data differs from its admitted catalog')
    validation_spec=config.get('validation_plan',{})
    if not validation_spec or file_sha(validation_spec['path'])!=validation_spec['sha256']:
        raise ValueError('rebuild CPU admission with the complete validation-cell plan')
    validation_plan=json.loads(Path(validation_spec['path']).read_text())
    if validation_plan['data_identity']!=validation.identity:
        raise ValueError('held-out validation plan differs from the admitted dataset')
    sequences = config['global_slots']//data.length
    accumulation = sequences//(world*config['microbatch'])
    if accumulation < 1 or accumulation*world*config['microbatch']*data.length != config['global_slots']:
        raise ValueError('global slots must contain integral all-rank microbatches')
    if config['block_sequences'] % sequences and sequences % config['block_sequences']:
        raise ValueError('mixture block and update sizes must nest')
    if data.length != validation.length: raise ValueError('train/validation context lengths differ')
    train_hashes = {s['payload']['sha256'] for s in data.shards}
    if train_hashes & {s['payload']['sha256'] for s in validation.shards}:
        raise ValueError('train and validation share payloads')
    if rank == 0:
        data.verify_files(out/'verified-train.json')
        validation.verify_files(out/'verified-validation.json')
    dist.barrier()
    from spark_cpt.train import build_model
    if not args.qualify_only and not (out/'native-admission.json').exists():
        raise ValueError('first run --qualify-only before starting the main campaign')
    dense_files = dense_identity(config['init'])
    build = SimpleNamespace(init=config['init'], precision='bf16', portable=config['portable'],
                            qat=False, activation_checkpointing=config['activation_checkpointing'])
    context_length = max(data.length, config['on_policy_context']) if config['on_policy_every'] else data.length
    model, recipe = build_model(build, context_length)
    model.config.gradient_checkpointing = config['activation_checkpointing']
    teacher, _ = build_model(build, context_length, path=config['init'])
    if dense_identity(config['init']) != dense_files:
        raise ValueError('dense checkpoint changed while loading teacher/student')
    quantization = apply_int2(model)
    quantization['output_head'] = 'untied' if model.lm_head is not None else 'tied'
    quantization['objective'] = 'generalized_jsd'
    quantization['jsd_beta'] = DIVERGENCE_BETA
    if config.get('ptq_init'):
        quantization['block_init'] = initialize_ptq(model, config['ptq_init'], dense_files,
            data.identity, config['tokenizer_sha256'])
        if rank == 0 and not args.resume:
            print(json.dumps(dict(event='block_init', kind='precomputed_ptq',
                                  method=quantization['block_init']['method'])), flush=True)
    else:
        quantization['block_init'] = dict(kind='progressive_weight_mse_then_native_q2k',
            steps_4bit=config['block_init_steps_4bit'], steps_2bit=config['block_init_steps_2bit'],
            lr=config['block_init_lr'])
        if not args.resume:
            init_report = progressive_reconstruct(model, steps_4bit=config['block_init_steps_4bit'],
                steps_2bit=config['block_init_steps_2bit'], lr=config['block_init_lr'])
            if rank == 0:
                print(json.dumps(dict(event='block_init', **init_report)), flush=True)
    opt = optimizer(model, config['lr'], config['range_lr_multiplier'])
    contract = dict(schema='spark_int2_qad_contract_v1', config=config, teacher=dense_files,
        cursor_unit='global_microsteps',
        sources=source_identity(), quantization=quantization, data_identity=data.identity,
        validation_identity=validation.identity, tokenizer_sha256=config['tokenizer_sha256'],
        torch_version=torch.__version__, hip=torch.version.hip, world=world, recipe=recipe)
    identities = [None]*world
    dist.all_gather_object(identities, digest(contract))
    if len(set(identities)) != 1: raise ValueError('ranks disagree on source/data/model/runtime identity')
    run = SimpleNamespace(model=model, opt=opt, device=device, rank=rank, world=world, out=out,
        state=dict(step=0, tokens=0, content_tokens=0, seconds=0., best_kl=None, cursor=0,
                   targets_by_bucket={}, targets_by_mode={}, targets_by_language={}))
    admission = out/'native-admission.json'
    if not args.qualify_only:
        proof = json.loads(admission.read_text())
        if (proof.get('contract_sha256') != digest(contract) or proof.get('passed') is not True
                or proof.get('world') != 2 or not args.resume):
            raise ValueError('first run --qualify-only; main run must resume its admitted state')
    checkpoints = sorted(out.glob('ckpt-????????.pt'))
    if checkpoints and not args.resume: raise ValueError('existing QAD state requires --resume')
    if args.resume:
        if not checkpoints: raise ValueError('no QAD checkpoint to resume')
        restore_boundary(run, checkpoints[-1], contract)
    if rank == 0:
        if (out/'contract.json').exists() and json.loads((out/'contract.json').read_text()) != contract:
            raise ValueError('existing output contract differs')
        atomic_json(out/'contract.json', contract)
    dist.barrier()
    student_hidden, teacher_hidden = HiddenForward(model), HiddenForward(teacher)
    network = torch.nn.parallel.DistributedDataParallel(student_hidden, device_ids=[device.index],
        broadcast_buffers=False, gradient_as_bucket_view=True)
    stopped = []
    signal.signal(signal.SIGTERM, lambda *_: stopped.append('SIGTERM'))
    signal.signal(signal.SIGINT, lambda *_: stopped.append('SIGINT'))
    def operands(batch):
        return (torch.from_numpy(batch['inputs']).to(device),
                torch.from_numpy(batch['targets']).to(device).ne(-100),
                DocumentLayout.from_cpu(batch['positions'], batch['segment_ids']).to(device))
    def evaluate():
        from spark_cpt.qad_validation import CELLS,load_row,summarize
        model.eval(); total = torch.zeros((len(CELLS),2), device=device, dtype=torch.float64)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for entry in validation_plan['rows'][rank::world]:
                batch=load_row(validation,entry,config['source_to_bucket'])
                x, mask, layout = operands(batch)
                hs, ht = student_hidden(x, layout), teacher_hidden(x, layout)
                groups=torch.from_numpy(batch['groups']).to(device)
                for group in np.unique(batch['groups']):
                    if group<0:continue
                    selected=mask & groups.eq(int(group))
                    total[group,0] += forward_kl_sum(hs, ht, model.output_weight,
                        teacher.output_weight, selected, config['head_chunk']).detach().double()
                    total[group,1] += selected.sum()
        dist.all_reduce(total)
        values=total.cpu().numpy()
        result=summarize(values[:,0].tolist(),values[:,1].tolist(),run.state.get('validation_baseline'))
        run.state.setdefault('validation_baseline',result['baseline']);model.train()
        log(dict(event='validation',step=run.state['step'],**{k:v for k,v in result.items() if k!='baseline'}))
        return result
    maximum = min(config['max_updates'], math.ceil(data.micro_steps()/accumulation))
    if args.qualify_only: maximum = min(maximum, run.state['step']+2)
    started = time.monotonic()
    initial_tokens = run.state['tokens']
    recovery_sampler = None
    log(dict(event='start', step=run.state['step'], world=world, format=FORMAT, qualification=args.qualify_only))
    initial_validation=evaluate()
    last_validation_step=run.state['step']
    if run.state.get('best_metric') is None:
        run.state['best_metric']=[initial_validation['worst_relative_kl'],initial_validation['teacher_kl']]
        run.state['best_kl']=initial_validation['teacher_kl']
        initial_path=save_boundary(run,contract,config,log)
        if rank==0:link_best_checkpoint(initial_path,out/'best-balanced-training-state.pt',lock_path=out.parent/'.checkpoint.lock')
    while run.state['step'] < maximum and run.state['tokens'] < target_limit:
        halt = torch.tensor(int(bool(stopped) or (out/'STOP').exists()
            or time.time() >= config['deadline_epoch']-180), device=device)
        dist.all_reduce(halt, op=dist.ReduceOp.MAX)
        if halt.item(): break
        begin = time.monotonic()
        remaining=data.micro_steps()-run.state['cursor']
        if remaining<=0:break
        actual_accumulation=min(accumulation,remaining)
        batches, counts, languages = data.update(run.state['cursor'], actual_accumulation)
        on_policy = (config['on_policy_every'] > 0 and run.state['step'] >= config['on_policy_start_update']
                     and (run.state['step']+1) % config['on_policy_every'] == 0)
        if on_policy:
            from spark_cpt.qad_int2 import sampler_class
            from spark_cpt.rollout import Sampler
            from spark_cpt.qad_onpolicy import generated_batches
            if recovery_sampler is None:
                replica, _ = build_model(build, context_length, path=config['init'])
                recovery_sampler = sampler_class(Sampler)(replica, graphs=False, kernels=False)
            recovery_sampler.load_from(model)
            batches, counts, languages = generated_batches(recovery_sampler, batches,
                context_length=context_length, caps=config['on_policy_caps'],
                seed=config['seed']+run.state['step']*world*accumulation+rank*accumulation)
        local = torch.tensor([counts['targets'], counts['content_tokens']], device=device, dtype=torch.float64)
        dist.all_reduce(local); targets, content = map(int, local.tolist())
        from spark_cpt.qad_data import BUCKETS, MODES, LANGS
        inventory = [('bucket', b) for b in BUCKETS]+[('mode', m) for m in MODES]+[('language', l) for l in ('en', *LANGS)]
        domain = torch.tensor([counts[k+'/'+v] for k, v in inventory], device=device, dtype=torch.int64)
        dist.all_reduce(domain)
        actual = domain.tolist()
        if sum(actual[:len(BUCKETS)]) != targets: raise RuntimeError('QAD domain-token accounting differs')
        if targets <= 0: raise RuntimeError('no scored assistant targets')
        for group in opt.param_groups:
            group['lr'] = group['base_lr']*lr_scale(run.state['tokens']+targets, config)
        opt.zero_grad(set_to_none=True); total_kl = torch.zeros((), device=device, dtype=torch.float64)
        for number, batch in enumerate(batches):
            x, mask, layout = operands(batch)
            sync = network.no_sync() if number+1 < len(batches) else contextlib.nullcontext()
            with sync, torch.autocast('cuda', dtype=torch.bfloat16):
                with torch.no_grad(): ht = teacher_hidden(x, layout)
                hs = network(x, layout)
                kl = forward_kl_sum(hs, ht, model.output_weight,
                    teacher.output_weight, mask, config['head_chunk'])
                loss = kl*(world/targets)
                loss.backward(); total_kl += kl.detach().double()
        dist.all_reduce(total_kl)
        value = float(total_kl/targets)
        if not math.isfinite(value) or value > config['max_teacher_kl']:
            raise RuntimeError('invalid teacher KL; stopping before optimizer step')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=True)
        opt.step(); project_ranges(model); model.clear_fp8_weight_cache(); torch.cuda.synchronize()
        run.state['step'] += 1; run.state['cursor'] += actual_accumulation
        run.state['tokens'] += targets; run.state['content_tokens'] += content
        for (kind, cell), count in zip(inventory, actual):
            field = run.state['targets_by_'+kind]
            field[cell] = field.get(cell, 0)+count
        run.state['seconds'] += time.monotonic()-begin
        rate = (run.state['tokens']-initial_tokens)/max(1e-6, time.monotonic()-started)
        log(dict(event='update', step=run.state['step'], targets=targets, teacher_kl=value,
            gradient_norm=float(norm), seconds=time.monotonic()-begin,
            tokens=run.state['tokens'], sequences_by_language=languages,
            targets_by_bucket=run.state['targets_by_bucket'], targets_by_mode=run.state['targets_by_mode'],
            targets_by_language=run.state['targets_by_language'], scored_targets_per_second=rate,
            on_policy=on_policy, generated_targets_local=counts['generated_targets'],
            capped_rows_local=counts['capped_rows'],
            remaining_budget_seconds=max(0., config['total_target_tokens']-run.state['tokens'])/rate,
            peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))
        improved = False
        if run.state['step'] % config['eval_every'] == 0 or run.state['step'] == maximum:
            score = evaluate(); metric=[score['worst_relative_kl'],score['teacher_kl']]
            last_validation_step=run.state['step']
            improved = metric < run.state['best_metric']
            if improved:run.state['best_metric']=metric;run.state['best_kl']=score['teacher_kl']
        if improved or run.state['step'] % config['checkpoint_every'] == 0 or run.state['step'] == maximum:
            path = save_boundary(run, contract, config, log)
            if improved and rank == 0:
                link_best_checkpoint(path, out/'best-balanced-training-state.pt', lock_path=out.parent/'.checkpoint.lock')
    final_improved=False
    if last_validation_step!=run.state['step']:
        score=evaluate();metric=[score['worst_relative_kl'],score['teacher_kl']]
        if metric<run.state['best_metric']:
            run.state['best_metric']=metric;run.state['best_kl']=score['teacher_kl'];final_improved=True
    final_path=save_boundary(run, contract, config, log)
    if final_improved and rank==0:
        link_best_checkpoint(final_path,out/'best-balanced-training-state.pt',lock_path=out.parent/'.checkpoint.lock')
    if args.qualify_only:
        projections = native_reconstruction_check(model)
        rollout = rollout_probe(model, build, config, data.length)
        # Reload the *real* optimizer/ranges/RNG checkpoint at the same boundary.
        restore_boundary(run, sorted(out.glob('ckpt-????????.pt'))[-1], contract)
        if run.state['step'] < 2 or projections != 4*len(model.layers):
            raise RuntimeError('incomplete native QAD admission')
        vector = torch.cat([p.detach().flatten()[::max(1, p.numel()//32)].double()
                            for p in model.parameters()])
        signature = torch.stack((vector.sum(), vector.square().sum()))
        signatures = [torch.empty_like(signature) for _ in range(world)]
        dist.all_gather(signatures, signature)
        if not all(torch.equal(signatures[0], value) for value in signatures):
            raise RuntimeError('native QAD ranks are not synchronized')
        if any(p.grad is not None for p in teacher.parameters()):
            raise RuntimeError('frozen teacher received gradients')
        if rank == 0:
            atomic_json(admission, dict(passed=True, world=world, step=run.state['step'],
                contract_sha256=digest(contract), projections_checked=projections,
                exact_checkpoint_reloaded=True, packed_weight_reconstruction=True,
                rank_parameters_synchronized=True, teacher_frozen=True,
                quantized_rollout_probe=rollout,
                native_inference_quality_qualified=False, seconds=time.monotonic()-started))
    log(dict(event='end', step=run.state['step'], tokens=run.state['tokens']))
    dist.destroy_process_group()
    if ownership is not None: ownership.close()


if __name__ == '__main__': main()
