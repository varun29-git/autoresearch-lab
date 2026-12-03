from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import torch

from agent_rl.protocol import Template
from agent_rl.sandbox_client import SandboxClient
from agent_rl.response_limits import response_caps, reset_monitor_for_caps
from spark_cpt.opd_checkpoint import restore_exact, restore_forward_fork, save_exact, link_best_checkpoint
from spark_cpt.opd_objective import SharedSupport
from spark_cpt.opd_prepared import PreparedOPDRun
from spark_cpt.opd_monitor import select_rows, instruction_rows, evaluate as monitor_evaluate, regression
from spark_cpt.opd_objective import supported_sampler
from spark_cpt.rl_train import Dist, EOS, PAD, save
from spark_cpt.rollout import Sampler
from spark_cpt.train import build_model, build_optimizer
from terminus.hashing import file_sha256


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--teacher-init", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--monitor-file", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--support", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fork-from")
    parser.add_argument("--fork-sha256")
    parser.add_argument("--fork-preserve-state", action='store_true')
    parser.add_argument("--sandbox-endpoint")
    parser.add_argument("--sandbox-token")
    parser.add_argument("--sandbox-ca")
    parser.add_argument("--sandbox-monitor-token")
    parser.add_argument("--identities", required=True)
    parser.add_argument("--id-map", required=True)
    parser.add_argument("--instruction-monitor", nargs='*', default=[])
    parser.add_argument("--prompts-per-rank", type=int, default=64)
    parser.add_argument("--agent-prompts-per-rank", type=int, default=24)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--rollout-rows", type=int, default=128)
    parser.add_argument("--prefill-tokens", type=int, default=32768)
    parser.add_argument("--update-targets", type=int, default=262144)
    parser.add_argument("--max-waves", type=int, default=8)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--pack-length", type=int, default=16384)
    parser.add_argument("--response-cap-off", type=int)
    parser.add_argument("--response-cap-thinking", type=int)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--hours", type=float, default=22.0)
    parser.add_argument("--deadline")
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-per-pool", type=int, default=36)
    parser.add_argument("--monitor-temperature", type=float, default=0.6)
    parser.add_argument('--validation-manifest')
    parser.add_argument('--monitor-minutes',type=float,default=90.)
    parser.add_argument('--monitor-minimum-targets',type=int,default=5_000_000)
    parser.add_argument('--instruction-prefix-share',type=float,default=.5)
    parser.add_argument('--wave-target-multiple',type=float)
    parser.add_argument('--recent-curriculum',action='store_true')
    parser.add_argument('--agent-native-share',type=float,default=0.)
    parser.add_argument('--native-agent-coefficient',type=float,default=.2)
    parser.add_argument('--allow-tool-commentary',action='store_true')
    parser.add_argument('--trace-every',type=int,default=0)
    parser.add_argument('--opd-head',choices=('reference','fused'),default='reference')
    parser.add_argument('--rollout-engine',choices=('host','graph'),default='host')
    parser.add_argument('--flash-prefill',action='store_true')
    parser.add_argument('--pinned-checkpoint-copy',action='store_true')
    parser.add_argument('--async-checkpoints',action='store_true')
    parser.add_argument('--checkpoint-space-wait-seconds',type=float,default=0.)
    parser.add_argument('--performance-transition')
    parser.add_argument('--performance-transition-sha256')
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--drop", type=float, default=0.03)
    parser.add_argument("--seed", default="prepared-opd-v2")
    parser.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--portable", action="store_true")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--reserve-gib", type=int, default=440)
    args = parser.parse_args(argv)
    try:
        args.response_caps=response_caps(args.response_cap_off,args.response_cap_thinking)
    except ValueError as error:
        parser.error(str(error))
    if args.validation_manifest and (not args.sandbox_monitor_token or not math.isfinite(args.monitor_minutes) or args.monitor_minutes<=0
                                    or args.monitor_minimum_targets<0):
        parser.error('versioned validation requires monitor credentials and positive cadence')
    if (not 0<=args.agent_native_share<.5 or not math.isfinite(args.native_agent_coefficient)
            or args.native_agent_coefficient<=0 or args.trace_every<0):
        parser.error('invalid native agent allocation, coefficient or trace cadence')
    if not 0<args.instruction_prefix_share<=1 or (args.wave_target_multiple is not None and
            (not math.isfinite(args.wave_target_multiple) or args.wave_target_multiple<1)):
        parser.error('invalid instruction allocation or wave target bound')
    if bool(args.fork_from)!=bool(args.fork_sha256):parser.error('fork path and hash must be provided together')
    if args.fork_preserve_state and not args.fork_from:parser.error('preserving state requires a declared fork')
    if bool(args.performance_transition) != bool(args.performance_transition_sha256):
        parser.error('performance transition requires a pinned receipt')
    if args.async_checkpoints and args.pinned_checkpoint_copy:
        parser.error('asynchronous checkpoints use their own qualified CPU staging policy')
    if (not math.isfinite(args.checkpoint_space_wait_seconds) or args.checkpoint_space_wait_seconds<0
            or args.checkpoint_space_wait_seconds>900 or args.checkpoint_space_wait_seconds and not args.async_checkpoints):
        parser.error('checkpoint space wait requires asynchronous publication and a budget in [0,900] seconds')
    if args.portable:
        args.precision = "bf16"
    if args.deadline:
        from datetime import datetime
        args.deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).timestamp()
    args.group = args.samples
    args.langs = ""
    args.modes = {}
    args.kl = 0.0
    args.qat = False
    return args


def shared_support(path):
    document = json.loads(Path(path).read_text())
    return SharedSupport(tuple(document["input_ids"]), tuple(document["generation_ids"]),
                         document["tokenizer_sha256"], document["id_map_sha256"])


def validate_inputs(args, receipt, support):
    if getattr(args,'validation_manifest',None):
        if file_sha256(args.validation_manifest)!=receipt.get('validation_manifest_sha256'):
            raise ValueError('validation protocol differs from admitted data receipt')
        specification=json.loads(Path(args.validation_manifest).read_text())
        if args.response_caps!=specification['response_caps'] or args.monitor_temperature!=specification['inference_temperature']:
            raise ValueError('validation decoding differs from pinned protocol')
        if args.allow_tool_commentary!=specification.get('agent_protocol',{}).get('allow_commentary',False):
            raise ValueError('training and validation action policies differ')
    if file_sha256(args.tokenizer) != support.tokenizer_sha256:
        raise ValueError('tokenizer differs from shared-support contract')
    if file_sha256(args.id_map) != support.id_map_sha256:
        raise ValueError('ID map differs from shared-support contract')
    for name, path in [('train', args.train), ('monitor', args.monitor_file)]:
        expected = receipt['files'][name]['sha256']
        if file_sha256(path) != expected:
            raise ValueError(name+' content differs from admitted receipt')
    for path, expected in receipt.get('source_hashes', {}).items():
        if file_sha256(path) != expected:
            raise ValueError('prepared source changed after pack admission: '+path)
    identities = json.loads(Path(args.identities).read_text())
    required = [args.weights, str(Path(args.teacher_init)/'model.safetensors')]
    for path in required:
        if path not in identities or file_sha256(path) != identities[path]['sha256']:
            raise ValueError('model content differs from pinned identity: '+path)
    resumed_exact = getattr(args,'resume',False) and any(Path(args.output).glob('ckpt-????????.pt'))
    if getattr(args,'fork_from',None) and not resumed_exact and file_sha256(args.fork_from)!=args.fork_sha256:
        raise ValueError('forward-fork checkpoint hash differs')
    return {path: identities[path]['sha256'] for path in required}


def main(argv=None):
    args = arguments(argv)
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist = Dist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output)
    primary = dist.rank == 0
    if primary:
        output.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(Path(args.receipt).read_text())
    if not receipt.get("admitted"):
        raise ValueError("prepared OPD pack is not admitted")
    checkpoints = sorted(output.glob("ckpt-????????.pt"))
    if checkpoints and not args.resume:
        raise ValueError("output contains exact checkpoints; pass --resume")
    support = shared_support(args.support)
    identities = [None]
    if primary:
        try:
            identities[0] = dict(ok=True, identities=validate_inputs(args, receipt, support))
        except Exception as error:
            identities[0] = dict(ok=False, error=str(error))
    if dist.on:
        dist.dist.broadcast_object_list(identities, src=0)
    if not identities[0]['ok']:
        raise ValueError('input qualification failed: '+identities[0]['error'])
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(args.tokenizer)
    model, recipe = build_model(args, args.pack_length + 8)
    reference, _ = build_model(args, 32768, path=args.init)
    teacher, _ = build_model(args, args.pack_length + 8, path=args.teacher_init)
    source = checkpoints[-1] if checkpoints else Path(args.fork_from or args.weights)
    if not checkpoints:
        loaded = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
        model.load_state_dict(loaded["model"], strict=True)
        del loaded
    optimizer = build_optimizer(model, SimpleNamespace(
        train_rows_from=0, peak_lr=args.lr, weight_decay=args.weight_decay))
    sampler_class = supported_sampler(Sampler, support)
    sampler = sampler_class(reference, eos_ids=(EOS,), pad_id=PAD,
                            graph_loop=args.rollout_engine == 'graph', flash_prefill=args.flash_prefill)
    sandbox = None
    agent_monitor = None
    template = None
    if args.sandbox_endpoint and args.sandbox_token:
        credential = json.loads(Path(args.sandbox_token).read_text())
        token = credential if isinstance(credential, str) else credential.get("token") or credential["train"]
        sandbox = SandboxClient(args.sandbox_endpoint, token, cafile=args.sandbox_ca)
        capabilities = sandbox.capabilities()
        if not capabilities.get("code_check"):
            raise ValueError("admitted sandbox lacks code checking")
        template = Template(args.init + "/chat_template.jinja", args.tokenizer)
        # Install before any code monitor can run. Fail closed on transport
        # errors; generated programs never execute on the GPU node.
        from spark_cpt.remote_code_reward import install
        install(args.sandbox_endpoint, args.sandbox_token, cafile=args.sandbox_ca)
        if args.sandbox_monitor_token:
            monitor_token = json.loads(Path(args.sandbox_monitor_token).read_text())['monitor']
            agent_monitor = SandboxClient(args.sandbox_endpoint, monitor_token, cafile=args.sandbox_ca, timeout=240)
    if sandbox is None:
        raise ValueError('isolated code and agent sandbox required')
    run = PreparedOPDRun(args, model, sampler, tokenizer, optimizer, dist, device,
                         teacher=teacher, support=support, sandbox_client=sandbox,
                         template=template, update_targets=args.update_targets,
                         max_waves=args.max_waves, autocast=None if device.type == "cuda" else contextlib.nullcontext)
    run.load_prepared([args.train])
    validation_manifest = None
    if args.validation_manifest:
        from spark_cpt.opd_validation_contract import load_manifest
        families={r['family'] for modes in run.prepared.values() for rows in modes.values() for r in rows}
        validation_manifest,selected=load_manifest(args.validation_manifest,forbidden_families=families)
    else:
        selected = select_rows(args.monitor_file, args.eval_per_pool)
        if args.response_caps:
            for rows in selected.values():
                for row in rows:
                    if row['objective']=='opd':row['cap']=args.response_caps[row['mode']]
        selected['instructions'] = instruction_rows(args.instruction_monitor, template,
            **({'caps':args.response_caps} if args.response_caps else {}))
    contract = {
        "schema": "prepared_five_bucket_opd_run_v2",
        "args": {key: value for key, value in vars(args).items() if key not in {"resume", "sandbox_token", "sandbox_monitor_token", "sandbox_ca", "performance_transition", "performance_transition_sha256"}},
        "recipe": recipe,
        "sandbox_transport": sandbox.transport_profile,
        "receipt_sha256": file_sha256(args.receipt),
        "support_sha256": support.sha256,
        "teacher_init": args.teacher_init,
        "model_identities": identities[0]['identities'],
        "train_sha256": receipt['files']['train']['sha256'],
        "monitor_sha256": receipt['files']['monitor']['sha256'],
        "instruction_monitor_sha256": {p:file_sha256(p) for p in args.instruction_monitor},
        "source_sha256": {str(p.relative_to(Path(__file__).parent.parent)): file_sha256(p)
                          for folder in ('spark_cpt', 'agent_rl')
                          for p in sorted((Path(__file__).parent.parent/folder).rglob('*.py'))},
        "world": dist.world,
        "validation_manifest_sha256":file_sha256(args.validation_manifest) if args.validation_manifest else None,
        "pools": {pool: len(rows) for pool, rows in selected.items()},
    }
    if args.performance_transition:
        contract['performance_transition_sha256'] = args.performance_transition_sha256
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    contract["contract_sha256"] = hashlib.sha256(encoded).hexdigest()
    contract_path = output/'contract.json'
    transition = None
    if args.performance_transition:
        if not checkpoints or not contract_path.exists():
            raise ValueError('performance transitions require an existing exact checkpoint lineage')
        from spark_cpt.opd_performance_transition import admit_transition
        transition=admit_transition(contract_path,contract,args.performance_transition,
            args.performance_transition_sha256,primary=primary,dist=dist)
    elif contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('existing run contract differs; use a forward-only fork directory')
    if primary and not contract_path.exists():
        contract_path.write_text(json.dumps(contract, indent=2, default=str))
    if checkpoints:
        restore_exact(run, checkpoints[-1], contract_sha256=contract["contract_sha256"],
                      performance_transition=transition)
    elif args.fork_from:
        if args.fork_preserve_state:
            previous=json.loads((Path(args.fork_from).parent/'contract.json').read_text())
            if previous['receipt_sha256']!=contract['receipt_sha256'] or previous['instruction_monitor_sha256']!=contract['instruction_monitor_sha256']:
                raise ValueError('preserving draw/monitor state requires identical admitted data')
        restore_forward_fork(run,args.fork_from,expected_sha256=args.fork_sha256,preserve_state=args.fork_preserve_state)
        if args.fork_preserve_state and not reset_monitor_for_caps(run.state,
                previous['args'].get('response_caps'),args.response_caps):
            if primary:
                link_best_checkpoint(Path(args.fork_from).parent/'best-training-state.pt',
                    output/'best-training-state.pt',lock_path=output.parent/'.checkpoint.lock')
            dist.barrier()
    if args.recent_curriculum:
        from spark_cpt.opd_curriculum import initialize_curriculum
        initialize_curriculum(run.state,run.mode_shares,run.token_shares,
            reset=bool(args.fork_from and not checkpoints and not args.fork_preserve_state))
    stop = []
    def request_stop(sig, _):
        stop.append(signal.Signals(sig).name)
        run.stop_requested = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def log(row):
        if not primary:
            return
        row = dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **row)
        with (output / "events.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    writer=None
    if args.async_checkpoints:
        from spark_cpt.opd_async_checkpoint import AsyncExactCheckpointer
        writer=AsyncExactCheckpointer(run,contract_sha256=contract['contract_sha256'],
            lock_path=output.parent/'.checkpoint.lock',reserve_bytes=args.reserve_gib*2**30,
            buffer_bytes=4*2**30,log=log,space_wait_seconds=args.checkpoint_space_wait_seconds)

    def checkpoint(background=False):
        if writer is not None:
            if writer.pending_step==run.state['step']:
                if not background:writer.poll(wait=True)
                return
            writer.poll(wait=True)
            if (output/f'ckpt-{run.state["step"]:08d}.pt').exists():return
            writer.submit()
            if not background:writer.poll(wait=True)
            return
        # A final boundary may already have been saved by periodic cadence.
        if (output/f'ckpt-{run.state["step"]:08d}.pt').exists():
            return
        begin=time.monotonic()
        verdict = save_exact(run, contract_sha256=contract["contract_sha256"],
                             lock_path=output.parent / ".checkpoint.lock",
                             reserve_bytes=args.reserve_gib * 2**30,
                             buffer_bytes=4 * 2**30,pinned_copy=args.pinned_checkpoint_copy)
        log({"event": "checkpoint", 'seconds':time.monotonic()-begin, **verdict})

    def evaluate():
        if validation_manifest:
            from spark_cpt.opd_validation import evaluate as evaluate_v2
            report=evaluate_v2(run,selected,manifest=validation_manifest,
                protocol_sha256=contract['validation_manifest_sha256'],code_client=agent_monitor,
                agent_client=agent_monitor,heartbeat=log,temperature=args.monitor_temperature)
        else:
            report = monitor_evaluate(run, selected, agent_client=agent_monitor, heartbeat=log,
                                      temperature=args.monitor_temperature)
        state = run.state
        if validation_manifest and not report['valid']:
            state['last_monitor_seconds']=time.time()-started
            state['last_monitor_targets']=sum(state['target_budget']['targets'].values())
            state['monitor_invalid_count']=state.get('monitor_invalid_count',0)+1
            log(dict(event='monitor_unavailable',step=state['step'],report=report,
                     model_penalized=False,consecutive=state['monitor_invalid_count']))
            if state['monitor_invalid_count']>=3:
                run.stop_requested=True
                log(dict(event='validation_unavailable_stop_requested',step=state['step']))
            return 'keep_unavailable'
        if validation_manifest:state['monitor_invalid_count']=0
        comparison = None
        if state['baseline'] is None:
            state['baseline'] = report
            state['best_report'] = report
            if validation_manifest:
                state['retention_anchor_v2']=report['indic_retention']
                state['domain_best_metrics']={}
            verdict = 'best'
        else:
            reference=dict(state['best_report'])
            if validation_manifest:
                from spark_cpt.opd_validation_contract import compare
                reference['indic_retention']=state['retention_anchor_v2']
                comparison=compare(report,reference)
            else:
                reference['indic_retention']=state.get('retention_anchor',state['baseline']['indic_retention'])
                comparison = regression(report, reference)
            state['strikes'] = state['strikes']+1 if comparison['bad'] else 0
            verdict = 'restore' if state['strikes'] >= 2 else 'keep'
            improved=(comparison['can_select_best'] if validation_manifest else
                      not comparison['bad'] and report['_composite'] > state['best_report']['_composite'])
            if improved:
                verdict = 'best'; state['best_report'] = report; state['strikes'] = 0
        if validation_manifest:
            state['last_monitor_seconds']=time.time()-started
            state['last_monitor_targets']=sum(state['target_budget']['targets'].values())
            records=state.setdefault('domain_best_metrics',{})
            for domain in report['selection_domains']:
                if domain not in records or report[domain]['macro_accuracy']>records[domain]['macro_accuracy']:
                    records[domain]=dict(step=state['step'],macro_accuracy=report[domain]['macro_accuracy'],
                        metric_record_only=True)
        if verdict == 'best':
            state['best'] = dict(step=state['step'], composite=report['_composite'])
        log({"event": "eval", "step": run.state["step"], "verdict": verdict, "report": report})
        if comparison:
            log(dict(event='selection_comparison', step=state['step'], **comparison))
        if verdict == 'best':
            run.state['seconds'] = time.time()-started
            checkpoint()
            if primary:
                link_best_checkpoint(output/f'ckpt-{run.state["step"]:08d}.pt',
                    output/'best-training-state.pt',lock_path=output.parent/'.checkpoint.lock')
        if verdict == "restore":
            dist.barrier()
            best = torch.load(output / "best-training-state.pt", map_location='cpu', mmap=True, weights_only=False)
            model.load_state_dict(best["model"], strict=True)
            optimizer.load_state_dict(best['optimizer'])
            del best
            model.clear_fp8_weight_cache()
            run.state["lr_scale"] *= 0.5
            state['strikes'] = 0; state['restores'] += 1
            log(dict(event='restore_exact_best_weights_and_moments', step=state['step'],
                     retained_work_ledger=True, best=state['best']))
            if state['restores'] >= 3:
                verdict = 'end'
        dist.barrier()
        return verdict

    started = time.time() - run.state.get("seconds", 0.0)
    run.stop_at = min(started+args.hours*3600, args.deadline or float('inf'))
    log({"event": "start", "step": run.state["step"], "world": dist.world,
         "pools": contract["pools"], "contract_sha256": contract["contract_sha256"],
         "response_caps":args.response_caps})
    if run.state["baseline"] is None:
        evaluate()
        checkpoint()
    elif args.fork_preserve_state and not checkpoints:
        checkpoint()
    run.event = log
    while run.state["step"] < args.max_steps:
        if writer is not None:writer.poll(wait=False)
        try:
            result = run.step_prepared()
        except StopIteration:
            checkpoint()
            log(dict(event='stopped', reason=stop[:1] or ['STOP file or deadline'], step=run.state['step']))
            break
        run.state["seconds"] = time.time() - started
        log(result | {"peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                      if device.type == "cuda" else 0.0})
        late = (time.time() - started > args.hours * 3600
                or (args.deadline is not None and time.time() > args.deadline))
        halt = dist.sum([float(bool(stop) or late)], device)[0] > 0
        verdict = None
        # Save immediately on stop. A slow monitor must not consume shutdown
        # grace or prevent the last optimizer update from becoming durable.
        if validation_manifest:
            from spark_cpt.opd_validation_contract import monitor_due
            due=monitor_due(run.state,seconds=time.time()-started,
                targets=sum(run.state['target_budget']['targets'].values()),minutes=args.monitor_minutes,
                minimum_targets=args.monitor_minimum_targets)
            due=dist.sum([float(due)],device)[0]>0
        else:due=run.state['step']%args.eval_every==0
        if not halt and (due or run.state["step"] == args.max_steps):
            verdict = evaluate()
        if halt or verdict == "end" or run.state["step"] % args.checkpoint_every == 0 or run.state["step"] == args.max_steps:
            checkpoint(background=args.async_checkpoints and not (halt or verdict=='end'
                or run.state['step']==args.max_steps))
        if halt or verdict == "end":
            log({"event": "stopped", "reason": stop[:1] or ["time budget"]})
            break
    checkpoint()
    if writer is not None:writer.close()
    log({"event": "end", "step": run.state["step"], "best": run.state["best"]})
    if dist.on:
        dist.dist.destroy_process_group()


if __name__ == "__main__":
    main()
