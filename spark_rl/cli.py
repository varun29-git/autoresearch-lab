"""Unified CLI for dataset prep, sandbox stress test, 7-specialist RL, MOPD, and gating."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from spark_rl.specialists import SPECIALIST_ORDER, specialist_spec


def _cmd_smoke_sandbox(_args) -> int:
    from spark_rl.harness import stress_test_sandbox
    res = stress_test_sandbox()
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["ok"] else 1


def _cmd_prepare_data(args) -> int:
    from spark_rl.data import build_specialist_datasets
    manifest = build_specialist_datasets(
        output_dir=args.output,
        exclude_paths=args.exclude,
        local_tasks_jsonl=args.tasks_jsonl,
        use_s3=not args.no_s3,
        use_hf=args.include_hf,
        num_customer_worlds=args.customer_worlds,
        bucket=args.bucket,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0 if manifest.get('admitted') else 2


def _cmd_train_specialist(args) -> int:
    from spark_rl.engine import train_specialist
    spec = specialist_spec(args.domain)
    report = train_specialist(
        domain=args.domain,
        init_dir=args.init,
        weights_path=args.weights,
        train_path=args.train,
        heldout_path=args.heldout,
        output_dir=args.output,
        hours=args.hours if args.hours is not None else spec.hours,
        deadline=args.deadline,
        max_steps=args.max_steps,
        prompts_per_rank=args.prompts_per_rank,
        group_size=args.group if args.group is not None else spec.group_size,
        lr=args.lr if args.lr is not None else spec.lr,
        pack_length=args.pack_length,
        microbatch=args.microbatch,
        eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every,
        keep_last=args.keep_last,
        precision=args.precision,
        portable=args.portable,
        sdpo_coef=args.sdpo_coef,
        rlsd_alpha=args.rlsd_alpha,
        cispo=args.cispo,
        kl_coef=args.kl,
        resume=args.resume,
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


def _cmd_consolidate_mopd(args) -> int:
    from spark_rl.engine import run_mopd_consolidation
    teacher_map = {}
    for pair in args.teachers:
        if "=" not in pair:
            raise ValueError(f"Expected DOMAIN=CKPT_PATH, got {pair!r}")
        dom, ckpt = pair.split("=", 1)
        teacher_map[dom.strip()] = ckpt.strip()
    report = run_mopd_consolidation(
        init_dir=args.init,
        student_weights=args.weights,
        teacher_ckpts=teacher_map,
        data_root=args.data_root,
        output_dir=args.output,
        export_dir=args.export_dir,
        hours=args.hours,
        deadline=args.deadline,
        max_steps=args.max_steps,
        prompts_per_rank=args.prompts_per_rank,
        group_size=args.group,
        lr=args.lr,
        pack_length=args.pack_length,
        microbatch=args.microbatch,
        oprd_weight=args.oprd_weight,
        kl_cap=args.kl_cap,
        top_k=args.top_k,
        resident_teachers=not args.offload_teachers,
        parent_anchor_domains=tuple(args.parent_anchors),
        retention_eval_root=args.retention_eval_root,
        development_selection=args.development_selection,
        resume=args.resume,
        eval_every=args.eval_every,
        precision=args.precision,
        portable=args.portable,
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


def _cmd_eval_gate(args) -> int:
    from spark_rl.engine import run_eval_gate
    report = run_eval_gate(
        init_dir=args.init,
        weights_path=args.weights,
        data_root=args.data_root,
        baseline_report_path=args.baseline_report,
        output_path=args.output,
        portable=args.portable,
        precision=args.precision,
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report.get("gate", {}).get("passed", True) else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="spark-rl", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s0 = sub.add_parser("smoke-sandbox", help="Run Day-0 concurrent Python sandbox stress test.")
    s0.set_defaults(func=_cmd_smoke_sandbox)

    s1 = sub.add_parser("prepare-data", help="Build decontaminated specialist train/heldout JSONLs outside Git.")
    s1.add_argument("--output", required=True)
    s1.add_argument("--bucket", default="nemotron-training-data-us-east-1")
    s1.add_argument("--tasks-jsonl")
    s1.add_argument("--exclude", nargs="*", default=[])
    s1.add_argument("--no-s3", action="store_true")
    s1.add_argument("--include-hf", action="store_true")
    s1.add_argument("--customer-worlds", type=int, default=160)
    s1.set_defaults(func=_cmd_prepare_data)

    s2 = sub.add_parser("train-specialist", help="Train one domain specialist with JustRL+GSPO+SDPO/RLSD.")
    s2.add_argument("--domain", required=True, choices=list(SPECIALIST_ORDER))
    s2.add_argument("--init", required=True)
    s2.add_argument("--weights")
    s2.add_argument("--train", required=True)
    s2.add_argument("--heldout", required=True)
    s2.add_argument("--output", required=True)
    s2.add_argument("--hours", type=float)
    s2.add_argument('--deadline',type=float,help='Absolute UTC Unix campaign stop boundary')
    s2.add_argument("--max-steps", type=int, default=500)
    s2.add_argument("--prompts-per-rank", type=int, default=16)
    s2.add_argument("--group", type=int)
    s2.add_argument("--lr", type=float)
    s2.add_argument("--pack-length", type=int, default=16384)
    s2.add_argument("--microbatch", type=int, default=2)
    s2.add_argument("--eval-every", type=int, default=20)
    s2.add_argument('--checkpoint-every',type=int,default=20)
    s2.add_argument("--keep-last", type=int, default=3)
    s2.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    s2.add_argument("--portable", action="store_true")
    s2.add_argument("--sdpo-coef", type=float, default=0.25)
    s2.add_argument("--rlsd-alpha", type=float, default=0.25)
    s2.add_argument("--cispo", action="store_true")
    s2.add_argument("--kl", type=float, default=0.0)
    s2.add_argument("--resume", action="store_true")
    s2.set_defaults(func=_cmd_train_specialist)

    s3 = sub.add_parser("consolidate-mopd", help="Distill qualified specialists with chunked vocabulary KL.")
    s3.add_argument("--init", required=True)
    s3.add_argument("--weights")
    s3.add_argument("--teachers", nargs="+", required=True, help="DOMAIN=CKPT_PATH pairs.")
    s3.add_argument("--data-root", required=True)
    s3.add_argument("--output", required=True)
    s3.add_argument("--export-dir", required=True)
    s3.add_argument("--hours", type=float, default=36.0)
    s3.add_argument('--deadline',type=float,help='Absolute UTC Unix campaign stop boundary')
    s3.add_argument("--max-steps", type=int, default=400)
    s3.add_argument("--prompts-per-rank", type=int, default=8)
    s3.add_argument("--group", type=int, default=2)
    s3.add_argument("--lr", type=float, default=1e-6)
    s3.add_argument("--pack-length", type=int, default=16384)
    s3.add_argument("--microbatch", type=int, default=2)
    s3.add_argument("--oprd-weight", type=float, default=0.0, help="Disabled by default per diverged-teacher caution.")
    s3.add_argument("--kl-cap", type=float, default=6.0,help="Diagnostic KL threshold; never clips corrective gradients")
    s3.add_argument("--top-k", type=int, default=0, help="0: exact full-vocabulary distillation; positive: explicit conditional top-K approximation")
    s3.add_argument("--offload-teachers", action="store_true")
    s3.add_argument('--parent-anchors',nargs='*',default=[],choices=SPECIALIST_ORDER,
                    help='Explicit retention-only domains using the selected parent; never claimed as improved specialists')
    s3.add_argument('--retention-eval-root',help='Additional development-only protected episode suites')
    s3.add_argument('--development-selection',action='store_true',help='Keep nonregressing development candidates; independent release admission remains required')
    s3.add_argument("--eval-every", type=int, default=25)
    s3.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    s3.add_argument("--portable", action="store_true")
    s3.add_argument("--resume", action="store_true",help="Exact v2 recovery with identical model/data/teacher/recipe contracts")
    s3.set_defaults(func=_cmd_consolidate_mopd)

    s4 = sub.add_parser("eval-gate", help="Evaluate held-out suites across all domains and gate release.")
    s4.add_argument("--init", required=True)
    s4.add_argument("--weights")
    s4.add_argument("--data-root", required=True)
    s4.add_argument("--baseline-report")
    s4.add_argument("--output", required=True)
    s4.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    s4.add_argument("--portable", action="store_true")
    s4.set_defaults(func=_cmd_eval_gate)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
