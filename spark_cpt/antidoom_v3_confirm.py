"""Full English + Indic confirmation suite runner for AntiDoom v3 on MI300X/CUDA.

Reuses the repository's clean natural-completion evaluation loaders and scorers
(``repaired_opd_score/clean_eval.py`` and ``repaired_opd_score/clean_indic_suite.py``)
while sharing one vLLM engine per GPU and sharding deterministically across GPUs.

Covered benchmarks:
- English (cap=32768/16384): ``math500``, ``ifeval``, ``ifbench``
- Indic 7 languages ``hi,bn,ta,te,mr,gu,kn``: ``indic_jee_bench`` (32768),
  ``indic_mbpp``, ``bhashabench`` (limit=500), ``indic_ifeval``,
  ``indic_arc_challenge``, ``indic_humaneval``
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from typing import Any

from spark_cpt import antidoom_v3 as V
from spark_cpt.antidoom_mine import close_engine, engine, isolate_rocm_worker

INDIC_LANGS = ("hi", "bn", "ta", "te", "mr", "gu", "kn")

SUITE_SPECS: dict[str, dict[str, Any]] = {
    # English
    "math500": {"family": "en", "cap": 32768, "limit": None},
    "gsm8k": {"family": "en", "cap": 16384, "limit": None},
    "ifeval": {"family": "en", "cap": 16384, "limit": None},
    "ifbench": {"family": "en", "cap": 16384, "limit": None},
    "gpqa": {"family": "en", "cap": 8192, "limit": None},
    "aime2026": {"family": "en", "cap": 32768, "limit": None},
    "mmlu": {"family": "en", "cap": 16384, "limit": None},
    "mmlu_pro": {"family": "en", "cap": 32768, "limit": None},
    "livecodebench": {"family": "en", "cap": 32768, "limit": None},
    # Indic clean suite
    "milu_1_5": {"family": "indic", "cap": 16384, "limit": None, "langs": INDIC_LANGS},
    "bhashabench": {"family": "indic", "cap": 8192, "limit": 500, "langs": INDIC_LANGS},
    "indic_mmlu_pro": {"family": "indic", "cap": 8192, "limit": None, "langs": INDIC_LANGS},
    "indic_arc_challenge": {"family": "indic", "cap": 8192, "limit": None, "langs": INDIC_LANGS},
    "indic_gpqa": {"family": "indic", "cap": 8192, "limit": None, "langs": INDIC_LANGS},
    "indic_jee_bench": {"family": "indic", "cap": 32768, "limit": None, "langs": INDIC_LANGS},
    "indic_gsm8k": {"family": "indic", "cap": 32768, "limit": None, "langs": INDIC_LANGS},
    "indic_math_500": {"family": "indic", "cap": 32768, "limit": None, "langs": INDIC_LANGS},
    "indic_aime_2026": {"family": "indic", "cap": 32768, "limit": None, "langs": INDIC_LANGS},
    "indic_frontier_math": {"family": "indic", "cap": 32768, "limit": None, "langs": INDIC_LANGS},
    "indic_ifeval": {"family": "indic", "cap": 16384, "limit": None, "langs": INDIC_LANGS},
    "indic_humaneval": {"family": "indic", "cap": 16384, "limit": None, "langs": INDIC_LANGS},
    "indic_mbpp": {"family": "indic", "cap": 16384, "limit": None, "langs": INDIC_LANGS},
    "wmt24pp": {"family": "indic", "cap": 8192, "limit": None, "langs": INDIC_LANGS},
    "in22_gen": {"family": "indic", "cap": 8192, "limit": None, "langs": INDIC_LANGS},
    "in22_conv": {"family": "indic", "cap": 8192, "limit": None, "langs": INDIC_LANGS},
    "xorqa_in": {"family": "indic", "cap": 4096, "limit": None, "langs": INDIC_LANGS},
    "crosssum_in": {"family": "indic", "cap": 4096, "limit": None, "langs": INDIC_LANGS},
    "belebele": {"family": "indic", "cap": 4096, "limit": None, "langs": INDIC_LANGS},
}
DEFAULT_SUITES = tuple(SUITE_SPECS.keys())


def _import_clean_modules(workdir: Path, ifbench_root: Path | None):
    repo_root = Path(__file__).resolve().parents[1]
    clean_dir = repo_root / "repaired_opd_score"
    if str(clean_dir) not in sys.path:
        sys.path.insert(0, str(clean_dir))
    if ifbench_root and str(ifbench_root) not in sys.path:
        sys.path.insert(0, str(ifbench_root))
    import clean_eval  # type: ignore
    import clean_indic_suite  # type: ignore

    clean_eval.WORK = workdir
    clean_indic_suite.WORK = workdir
    return clean_eval, clean_indic_suite


def load_suite_rows(
    suite: str,
    *,
    workdir: Path,
    ifbench_root: Path | None = None,
) -> list[dict[str, Any]]:
    if suite not in SUITE_SPECS:
        raise ValueError(f"unknown confirmation suite: {suite}")
    spec = SUITE_SPECS[suite]
    limit = spec["limit"]
    if limit is None and os.environ.get("INDIC_LIMIT"):
        value = int(os.environ["INDIC_LIMIT"])
        limit = value if value > 0 else None
    clean_eval, clean_indic = _import_clean_modules(workdir, ifbench_root)

    if spec["family"] == "en":
        raw_rows = clean_eval.load_rows(suite, limit)
        out = []
        for i, r in enumerate(raw_rows):
            msg = clean_eval.prompt_messages(suite, r)[0]["content"]
            out.append({
                "suite": suite,
                "family": "en",
                "row_id": i,
                "lang": "en",
                "prompt": msg,
                "raw_row": r,
            })
        return out

    out = []
    for code in spec["langs"]:
        rows = clean_indic.TASK_LOADERS[suite](code, limit)
        for r in rows:
            out.append({
                "suite": suite,
                "family": "indic",
                "row_id": r["row_id"],
                "lang": code,
                "prompt": r["prompt"],
                "raw_row": r,
            })
    return out


def warm_suites(
    suites: list[str],
    cache_dir: Path,
    *,
    workdir: Path,
    ifbench_root: Path | None = None,
) -> dict[str, int]:
    """Load and cache all confirmation suite prompts on disk to prevent HF hub lock contention."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for suite in suites:
        p = cache_dir / f"{suite}.json"
        if p.exists():
            rows = json.loads(p.read_text())
        else:
            rows = load_suite_rows(suite, workdir=workdir, ifbench_root=ifbench_root)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, ensure_ascii=False))
            tmp.replace(p)
        counts[suite] = len(rows)
    return counts


def _score_suite_items(
    suite: str,
    rows: list[dict[str, Any]],
    outputs: list[Any],
    caps: list[int],
    *,
    eos_id: int,
    clean_eval,
    clean_indic,
) -> list[dict[str, Any]]:
    spec = SUITE_SPECS[suite]
    family = spec["family"]
    scorer_en = clean_eval.SCORERS[suite]() if family == "en" else None

    if family == "indic" and rows and rows[0]["raw_row"].get("kind") == "code":
        with ThreadPoolExecutor(max_workers=min(16, max(1, len(rows)))) as pool:
            scored_list = list(pool.map(
                lambda pair: clean_indic.score_item(pair[0]["raw_row"], pair[1].outputs[0].text),
                zip(rows, outputs),
            ))
    elif family == "indic":
        scored_list = [clean_indic.score_item(r["raw_row"], o.outputs[0].text) for r, o in zip(rows, outputs)]
    else:
        scored_list = [scorer_en(o.outputs[0].text, r["raw_row"]) for r, o in zip(rows, outputs)]

    items: list[dict[str, Any]] = []
    for idx, (row, out_obj, cap_i, scored) in enumerate(zip(rows, outputs, caps, scored_list)):
        piece = out_obj.outputs[0]
        gen_ids = list(piece.token_ids)
        text = piece.text
        finished = piece.finish_reason == "stop"
        if family == "en":
            raw = scored
            stop_gated = {k: bool(v) and finished for k, v in raw.items()}
        else:
            raw = {"correct": bool(scored["correct"]), **scored}
            stop_gated = {"correct": bool(scored["correct"]) and finished}
        items.append({
            "suite": suite,
            "family": family,
            "row_id": row["row_id"],
            "sample_id": 0,
            "lang": row["lang"],
            "finished": finished,
            "finish_reason": piece.finish_reason,
            "eos_emitted": bool(gen_ids and gen_ids[-1] == eos_id),
            "natural_closed": "</think>" in text,
            "capped": len(gen_ids) >= cap_i,
            "loop": V.find_token_ngram_loop(gen_ids) is not None,
            "generated_tokens": len(gen_ids),
            "effective_cap": cap_i,
            "raw": raw,
            "stop_gated": stop_gated,
        })
    return items


def summarize_suite(suite: str, items: list[dict[str, Any]], *, model_label: str = "") -> dict[str, Any]:
    if not items:
        raise ValueError(f"{suite} produced zero items")
    spec = SUITE_SPECS[suite]
    n = len(items)
    primary_key = "strict" if suite in ("ifeval", "ifbench") else "correct"
    summary: dict[str, Any] = {
        "suite": suite,
        "family": spec["family"],
        "model": model_label,
        "n": n,
        "cap": spec["cap"],
        "raw": round(sum(bool(x["raw"].get(primary_key, False)) for x in items) / n, 4),
        "stop_gated": round(sum(bool(x["stop_gated"].get(primary_key, False)) for x in items) / n, 4),
        "finished": round(sum(x["finished"] for x in items) / n, 4),
        "unfinished": round(sum(not x["finished"] for x in items) / n, 4),
        "eos_rate": round(sum(x["eos_emitted"] for x in items) / n, 4),
        "closed": round(sum(x["natural_closed"] for x in items) / n, 4),
        "capped": round(sum(x["capped"] for x in items) / n, 4),
        "loop": round(sum(x["loop"] for x in items) / n, 4),
        "avg_tokens": round(sum(x["generated_tokens"] for x in items) / n, 1),
    }
    if suite in ("ifeval", "ifbench"):
        summary["raw_loose"] = round(sum(bool(x["raw"].get("loose", False)) for x in items) / n, 4)
        summary["stop_gated_loose"] = round(sum(bool(x["stop_gated"].get("loose", False)) for x in items) / n, 4)
    if suite == "xorqa_in":
        summary["raw_f1"] = round(sum(float(x["raw"].get("f1", 0.0)) for x in items) / n, 4)
        summary["stop_gated_f1"] = round(
            sum(float(x["raw"].get("f1", 0.0)) for x in items if x["finished"]) / n, 4)
    if suite == "crosssum_in":
        try:
            from clean_indic_suite import compute_chrf_pp
        except ImportError:
            from repaired_opd_score.clean_indic_suite import compute_chrf_pp
        hyps = [x["raw"].get("hyp", "") for x in items]
        refs = [x["raw"].get("gold", "") for x in items]
        summary["raw_chrf_pp"] = compute_chrf_pp(hyps, refs)
        hyps_sg = [x["raw"].get("hyp", "") if x["finished"] else "" for x in items]
        summary["stop_gated_chrf_pp"] = compute_chrf_pp(hyps_sg, refs)
    if spec["family"] == "indic":
        cells: dict[str, Any] = {}
        for lang in spec["langs"]:
            grp = [x for x in items if x["lang"] == lang]
            if not grp:
                continue
            m = len(grp)
            cells[lang] = {
                "n": m,
                "raw": round(sum(bool(x["raw"].get("correct", False)) for x in grp) / m, 4),
                "stop_gated": round(sum(bool(x["stop_gated"].get("correct", False)) for x in grp) / m, 4),
                "finished": round(sum(x["finished"] for x in grp) / m, 4),
                "unfinished": round(sum(not x["finished"] for x in grp) / m, 4),
                "closed": round(sum(x["natural_closed"] for x in grp) / m, 4),
                "loop": round(sum(x["loop"] for x in grp) / m, 4),
                "avg_tokens": round(sum(x["generated_tokens"] for x in grp) / m, 1),
            }
        summary["cells"] = cells
    return summary


def run_worker(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    workdir = Path(args.workdir)
    ifbench_root = Path(args.ifbench_root) if args.ifbench_root else None
    clean_eval, clean_indic = _import_clean_modules(workdir, ifbench_root)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    shard = int(args.shard)
    shards = max(1, int(args.shards))
    cap_overrides = {}
    for part in str(getattr(args, "cap_overrides", "") or "").split(","):
        if "=" in part:
            key, _, val = part.partition("=")
            try:
                cap_overrides[key.strip()] = int(val)
            except ValueError:
                pass
    thinking = getattr(args, "thinking", "high") == "high"
    template_mode = getattr(args, "template_mode", "auto")
    pending = [s for s in suites if not (out_dir / f"{s}.json").exists() and not (out_dir / f"{s}_s{shard}.json").exists()]
    if not pending:
        print(json.dumps({"confirm_worker": shard, "status": "all_cached"}))
        return

    isolate_rocm_worker(shard)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = engine(
        str(args.model),
        seqs=args.seqs,
        gpu_mem=args.gpu_mem,
        worker_id=shard,
        max_model_len=getattr(args, "max_model_len", 32768),
    )
    try:
        for suite in pending:
            try:
                if cache_dir and (cache_dir / f"{suite}.json").exists():
                    all_rows = json.loads((cache_dir / f"{suite}.json").read_text())
                    if not all_rows:
                        all_rows = load_suite_rows(suite, workdir=workdir, ifbench_root=ifbench_root)
                else:
                    all_rows = load_suite_rows(suite, workdir=workdir, ifbench_root=ifbench_root)
                rows = all_rows[shard::shards]
                prompts = []
                prompt_format = getattr(args, "prompt_format", "chat")
                for row in rows:
                    if prompt_format == "alpaca":
                        rendered = f"### Instruction:\n{row['prompt']}\n\n### Response:\n"
                    else:
                        messages = []
                        system_prompt = getattr(args, "system_prompt", "")
                        if system_prompt:
                            messages.append({"role": "system", "content": system_prompt})
                        messages.append({"role": "user", "content": row["prompt"]})
                        kwargs = {"tokenize": False, "add_generation_prompt": True}
                        if template_mode == "thinking":
                            kwargs["enable_thinking"] = True
                            kwargs["reasoning_effort"] = "high"
                        elif template_mode == "plain":
                            kwargs["enable_thinking"] = False
                        else:  # auto
                            kwargs["enable_thinking"] = thinking
                            if thinking:
                                kwargs["reasoning_effort"] = "high"
                        try:
                            rendered = tok.apply_chat_template(messages, **kwargs)
                        except TypeError:
                            kwargs.pop("enable_thinking", None)
                            kwargs.pop("reasoning_effort", None)
                            rendered = tok.apply_chat_template(messages, **kwargs)
                        except ValueError:
                            # Tokenizer has no chat template; use Alpaca format.
                            rendered = f"### Instruction:\n{row['prompt']}\n\n### Response:\n"
                    prompts.append(tok.encode(rendered, add_special_tokens=False))
                req_cap = SUITE_SPECS[suite]["cap"]
                if suite in cap_overrides:
                    req_cap = cap_overrides[suite]
                ctx_limit = int(getattr(args, "max_model_len", 32768))
                caps = [max(1, min(req_cap, ctx_limit - len(ids) - 1)) for ids in prompts]
                outs = llm.generate(
                    [{"prompt_token_ids": ids} for ids in prompts],
                    [SamplingParams(temperature=0, max_tokens=c, seed=i) for i, c in enumerate(caps)],
                    use_tqdm=True,
                )
                items = _score_suite_items(
                    suite, rows, outs, caps,
                    eos_id=tok.eos_token_id,
                    clean_eval=clean_eval,
                    clean_indic=clean_indic,
                )
                shard_out = out_dir / f"{suite}_s{shard}.json"
                tmp = shard_out.with_suffix(".tmp")
                tmp.write_text(json.dumps({"suite": suite, "model": str(args.model), "items": items}, ensure_ascii=False))
                tmp.replace(shard_out)
                part_summary = summarize_suite(suite, items, model_label=str(args.model))
                print(json.dumps({"confirm_shard_done": suite, "shard": shard, **part_summary}), flush=True)
            except Exception as error:
                print(json.dumps({"confirm_shard_error": suite, "shard": shard,
                                  "error": type(error).__name__ + ": " + str(error)}), flush=True)
                continue
    finally:
        close_engine(llm)


def merge_suites(suites: list[str], out_dir: Path, summary_out: Path, *, shards: int = 1,
                 thinking: str = "high") -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for suite in suites:
        merged_file = out_dir / f"{suite}.json"
        if merged_file.exists():
            data = json.loads(merged_file.read_text())
            summaries[suite] = data["summary"]
            continue
        shard_files = [out_dir / f"{suite}_s{s}.json" for s in range(shards) if (out_dir / f"{suite}_s{s}.json").exists()]
        if not shard_files:
            continue
        all_items: list[dict[str, Any]] = []
        model_label = ""
        seen: set[tuple[str, int]] = set()
        for sf in shard_files:
            blob = json.loads(sf.read_text())
            model_label = model_label or blob.get("model", "")
            for it in blob.get("items", []):
                key = (str(it["lang"]), int(it["row_id"]))
                if key not in seen:
                    seen.add(key)
                    all_items.append(it)
        summary = summarize_suite(suite, all_items, model_label=model_label)
        tmp = merged_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"summary": summary, "items": all_items}, ensure_ascii=False))
        tmp.replace(merged_file)
        summaries[suite] = summary

    master = {
        "thinking": thinking,
        "suites": summaries,
        "overall": {
            "n_suites": len(summaries),
            "n_prompts": sum(s["n"] for s in summaries.values()),
            "mean_raw": round(sum(s["raw"] for s in summaries.values()) / max(1, len(summaries)), 4),
            "mean_stop_gated": round(sum(s["stop_gated"] for s in summaries.values()) / max(1, len(summaries)), 4),
            "mean_unfinished": round(sum(s["unfinished"] for s in summaries.values()) / max(1, len(summaries)), 4),
        },
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(master, indent=2))
    return master


def main() -> None:
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("warm")
    w.add_argument("--suites", default=",".join(DEFAULT_SUITES))
    w.add_argument("--cache-dir", required=True)
    w.add_argument("--workdir", default="/data/antidoom_v3")
    w.add_argument("--ifbench-root", default="")
    w.add_argument("--thinking", choices=("high", "off"), default="high")

    r = sp.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--suites", default=",".join(DEFAULT_SUITES))
    r.add_argument("--cache-dir", default="")
    r.add_argument("--workdir", default="/data/antidoom_v3")
    r.add_argument("--ifbench-root", default="")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--seqs", type=int, default=256)
    r.add_argument("--gpu-mem", type=float, default=0.88)
    r.add_argument("--max-model-len", type=int, default=32768)
    r.add_argument("--cap-overrides", default="", help="suite=cap,suite=cap")
    r.add_argument("--prompt-format", choices=("chat", "alpaca"), default="chat")
    r.add_argument("--system-prompt", default="")
    r.add_argument("--thinking", choices=("high", "off"), default="high")
    r.add_argument("--template-mode", choices=("auto", "thinking", "plain"), default="auto")

    m = sp.add_parser("merge")
    m.add_argument("--out-dir", required=True)
    m.add_argument("--summary-out", required=True)
    m.add_argument("--suites", default=",".join(DEFAULT_SUITES))
    m.add_argument("--shards", type=int, default=1)
    m.add_argument("--thinking", choices=("high", "off"), default="high")

    a = p.parse_args()
    if a.cmd == "warm":
        ib = Path(a.ifbench_root) if a.ifbench_root else None
        suites = [s.strip() for s in a.suites.split(",") if s.strip()]
        print(json.dumps(warm_suites(suites, Path(a.cache_dir), workdir=Path(a.workdir), ifbench_root=ib), indent=2))
    elif a.cmd == "run":
        run_worker(a)
    elif a.cmd == "merge":
        suites = [s.strip() for s in a.suites.split(",") if s.strip()]
        print(json.dumps(merge_suites(suites, Path(a.out_dir), Path(a.summary_out),
                                      shards=a.shards, thinking=a.thinking), indent=2))


if __name__ == "__main__":
    main()
