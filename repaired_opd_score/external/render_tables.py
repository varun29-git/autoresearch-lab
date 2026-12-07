"""Render Markdown comparison tables from EXTERNAL_BENCHMARKS.json.

The tables are context only.  Published protocols are not matched to our clean
harness, so every cell carries a source marker and the conflicts are listed
separately.

Run from the repository root:

    python repaired_opd_score/external/render_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import plan_rerun

HERE = Path(__file__).resolve().parent

GENERAL = [
    ("qwen3.5-2b", "Qwen3.5-2B"),
    ("gemma-4-e2b-it", "Gemma 4 E2B it"),
    ("ministral-3-3b-instruct-2512", "Ministral 3 3B"),
    ("lfm3-1.7b", "LFM3-1.7B"),
    ("granite-4.2-3b", "Granite 4.2 3B"),
    ("mobilellm-r2-2.5b", "MobileLLM-R2 2.5B"),
    ("nanbeige4.2-3b", "Nanbeige4.2-3B"),
    ("minicpm5-2b", "MiniCPM5-2B"),
]

INDIC = [
    ("sarvam-1", "Sarvam-1 2B"),
    ("param1-2.9b-instruct", "Param1 2.9B"),
    ("param2-17b-a2.4b-thinking", "Param2 17B-A2.4B"),
    ("sarvam-30b", "Sarvam 30B"),
    ("krutrim-2-instruct", "Krutrim-2 12B"),
    ("gnani-evon-v3.3-30b-a3b", "Gnani Evon 30B-A3B"),
    ("bharatgpt-3b-indic", "BharatGPT 3B"),
]

SPECIALIST = [
    ("minicpm5-2b", "MiniCPM5-2B"),
    ("deepseek-r1-distill-qwen-1.5b", "DeepSeek-R1-Distill-1.5B"),
    ("xlam-2-1b-fc-r", "xLAM-2-1B"),
]

GENERAL_COLS = [
    ("mmlu", "MMLU"),
    ("mmlu_pro", "MMLU-Pro"),
    ("gsm8k", "GSM8K"),
    ("math500", "MATH-500"),
    ("ifeval", "IFEval"),
    ("ifbench", "IFBench"),
    ("bfcl_v4", "BFCL v4"),
    ("gpqa", "GPQA"),
]

INDIC_COLS = [
    ("milu", "MILU"),
    ("arc_challenge_indic", "ARC-Indic"),
    ("mmlu_hi", "MMLU-Hi"),
    ("indicmmlu_pro", "IndicMMLU-Pro"),
    ("gsm8k", "GSM8K"),
    ("ifeval", "IFEval"),
]

SPECIALIST_COLS = [
    ("math500", "MATH-500"),
    ("aime2025", "AIME 2025"),
    ("gpqa", "GPQA"),
    ("bfcl_v4", "BFCL v4"),
]


def load() -> dict:
    return json.loads((HERE / "EXTERNAL_BENCHMARKS.json").read_text())


def pick(rows: list[dict], model: str, benchmark: str) -> dict | None:
    candidates = [r for r in rows if r["model"] == model and r["benchmark"] == benchmark]
    if not candidates:
        return None
    own = [r for r in candidates if r["source_card"] == f"{model}.md"]
    if own:
        thinking = [r for r in own if "thinking" in r["protocol"].lower()]
        return (thinking or own)[0]
    mobile = [r for r in candidates if r["source_card"] == "mobilellm-r2-2.5b.md"]
    if mobile:
        return mobile[0]
    minicpm = [r for r in candidates if r["source_card"] == "minicpm5-2b.md"]
    if minicpm:
        return minicpm[0]
    return candidates[0]


def marker(row: dict | None, model: str) -> str:
    if row is None:
        return ""
    if row["source_card"] == "mobilellm-r2-2.5b.md" and model != "mobilellm-r2-2.5b":
        return "†"
    if row["source_card"] == "minicpm5-2b.md" and model != "minicpm5-2b":
        return "‡"
    return ""


def cell(row: dict | None, model: str) -> str:
    if row is None:
        return "—"
    value = row["score"]
    text = f"{value:g}"
    return text + marker(row, model)


def render_matrix(title: str, models: list[tuple[str, str]], cols: list[tuple[str, str]], rows: list[dict], ours: dict, footnote: str = "") -> str:
    lines = [f"### {title}", ""]
    header = "| Model | " + " | ".join(label for _, label in cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    lines += [header, sep]
    for model, label in models:
        cells = [cell(pick(rows, model, bench), model) for bench, _ in cols]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    # ours
    ours_cells = []
    for bench, _ in cols:
        if bench == "gsm8k":
            ours_cells.append(f"{ours['results']['gsm8k']['raw']:g}")
        elif bench == "math500":
            ours_cells.append(f"{ours['results']['math500']['raw']:g}")
        elif bench == "ifeval":
            ours_cells.append(f"{ours['results']['ifeval']['strict']:g}")
        elif bench == "ifbench":
            ours_cells.append(f"{ours['results']['ifbench']['loose']:g} (loose)")
        elif bench == "bfcl_v4":
            ours_cells.append(f"{ours['results']['bfcl_v3_categories']['raw']:g} (v3)")
        elif bench == "milu":
            ours_cells.append(f"{ours['results']['milu']['pooled']:g}")
        elif bench == "arc_challenge_indic":
            ours_cells.append(f"{ours['results']['arc_indic']['pooled']:g}")
        else:
            ours_cells.append("—")
    lines.append("| **Ours (clean)** | " + " | ".join(ours_cells) + " |")
    lines.append("")
    if footnote:
        lines.append(footnote)
        lines.append("")
    return "\n".join(lines)


def dhir_value(rows: list[dict], model: str, benchmark: str) -> str:
    for row in rows:
        if row["model"] == model and row["benchmark"] == benchmark:
            return f"{row['score']:g}"
    return "—"


def main() -> None:
    data = load()
    rows = data["rows"]
    ours = data["ours"]

    out = [
        "# External comparison tables",
        "",
        "> Context only. Published protocols are not matched to our clean harness.",
        "> `†` = value from the MobileLLM-R2 comparison table; `‡` = value from the",
        "> MiniCPM5-2B comparison table; unmarked = the model's own card. `—` = not",
        "> reported. See `EXTERNAL_BENCHMARKS.json` for the full row-level manifest.",
        "> Sarvam-M and IndicGemma have no published benchmark table and appear only",
        "> in the rerun spec.",
        "",
        render_matrix("Latest general models", GENERAL, GENERAL_COLS, rows, ours,
                      "Ministral 3 3B reports MATH Maj@1 83.0, not MATH-500, so the MATH-500 cell is left blank. "
                      "Our IFBench is the loose metric; strict is 31.0. Our BFCL is v3 multiple/parallel/irrelevance, not v4 overall."),
        render_matrix("Latest Indic models", INDIC, INDIC_COLS, rows, ours,
                      "Sarvam-1 is a base completion model; its only published numbers are MMLU 44.44 and ARC-Challenge 58.50. "
                      "No vendor in this set publishes Belebele, so that column is omitted. Our MMLU-Hi is legacy-assisted and not shown."),
        render_matrix("Specialist upper bounds", SPECIALIST, SPECIALIST_COLS, rows, ours,
                      "DeepSeek-R1-Distill-1.5B reports AIME 2024 28.9, not AIME 2025. xLAM-2-1B shows BFCL v3 only as an image, so no numeric cell is available."),
        "### Dhīr (ZenteiQ) published comparison",
        "",
        "| Benchmark | Ours (clean) | Dhīr 2B | Dhīr 5B MoE | Protocol note |",
        "|---|---:|---:|---:|---|",
        f"| MILU | {ours['results']['milu']['pooled']:g} | — | {dhir_value(rows, 'dhir-5b-a1.7b', 'milu')} | Ours: 7 languages, 5-shot generation. Dhīr protocol not stated. |",
        f"| Belebele | {ours['results']['belebele']['pooled']:g} | {dhir_value(rows, 'dhir-2b', 'belebele')} | {dhir_value(rows, 'dhir-5b-a1.7b', 'belebele')} | Ours: 7 languages, 0-shot. Dhīr: 20 languages. |",
        f"| IFEval strict | {ours['results']['ifeval']['strict']:g} | {dhir_value(rows, 'dhir-2b', 'ifeval')} | {dhir_value(rows, 'dhir-5b-a1.7b', 'ifeval')} | English strict; harness may differ. |",
        f"| GSM8K | {ours['results']['gsm8k']['raw']:g} | {dhir_value(rows, 'dhir-2b', 'gsm8k')} | {dhir_value(rows, 'dhir-5b-a1.7b', 'gsm8k')} | English; shots and CoT not stated. |",
        f"| BFCL v3 | {ours['results']['bfcl_v3_categories']['raw']:g} (multiple/parallel/irrelevance) | {dhir_value(rows, 'dhir-2b', 'bfcl_v3')} (AST) | {dhir_value(rows, 'dhir-5b-a1.7b', 'bfcl_v3')} (AST) | Category sets differ; not a matched score. |",
        f"| Indic-ARC-Challenge | {ours['results']['indic_arc_challenge']['pooled']:g} | — | — | Dhīr does not report this benchmark. |",
        f"| Indic-AIME-2026 | {ours['results']['indic_aime_2026']['pooled']:g} | — | — | 30 problems per language; Dhīr does not report. |",
        f"| Indic-HumanEval | {ours['results']['indic_humaneval']['pooled']:g} | — | — | 164 problems per language; Dhīr reports combined HumanEval+MBPP instead. |",
        f"| Indic-MBPP | {ours['results']['indic_mbpp']['pooled']:g} (Shard B only) | — | — | Shard A pending; Dhīr reports combined HumanEval+MBPP instead. |",
        f"| MATH-500 | {ours['results']['math500']['raw']:g} | — | — | Dhīr does not report MATH-500. |",
        f"| HumanEval + MBPP | — | {dhir_value(rows, 'dhir-2b', 'humaneval_mbpp')} | {dhir_value(rows, 'dhir-5b-a1.7b', 'humaneval_mbpp')} | Not in our clean suite. |",
        "",
        "Dhīr's card explicitly states that neither model has a reasoning mode and makes no",
        "scientific or engineering reasoning claim. Our checkpoint emits `<think>` traces,",
        "so the comparison is capability-asymmetric as well as protocol-mismatched.",
        "",
        "## Source conflicts",
        "",
        "| Model | Benchmark | Values | Sources | Spread | Note |",
        "|---|---|---|---|---:|---|",
    ]
    for conflict in data["conflicts"]:
        values = ", ".join(f"{v:g}" for v in conflict["values"])
        sources = ", ".join(conflict["sources"])
        out.append(
            f"| {conflict['model']} | {conflict['benchmark']} | {values} | "
            f"{sources} | {conflict['spread']:g} | {conflict['note']} |"
        )
    out += [
        "",
        "## Excluded unverified claims",
        "",
        "| Model | Benchmark | Claimed | Reason |",
        "|---|---|---:|---|",
    ]
    for item in data["excluded_unverified"]:
        out.append(
            f"| {item['model']} | {item['benchmark']} | {item['claimed']:g} | {item['reason']} |"
        )
    out += [
        "",
        "## Optional future work (not executed)",
        "",
        "No external model was run through the clean harness for this paper. The",
        "spec below is retained for future work only. Contexts: MATH-500 32K, other",
        "thinking-heavy tasks 16K, code 8K. Greedy decoding, natural completion, no",
        "forced closure, no repetition detector. The machine-readable spec is",
        "`rerun_specs.json`; `plan_rerun.py` validates it and prints dry-run commands",
        "without launching a GPU. Architecture and template flags are recorded in",
        "`tokenizer_probe.json`.",
        "",
        "| Priority | Model | Params | Fit | vLLM | Template | Readiness | Tasks |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    spec = plan_rerun.load()
    for model in sorted(spec["models"], key=lambda m: m["priority"]):
        tasks = ", ".join(spec["task_sets"][model["task_set"]])
        out.append(
            f"| {model['priority']} | {model['id']} | {model['params']} | "
            f"{model['fit']} | {model['vllm']} | {model['template_mode']} | "
            f"{plan_rerun.readiness(model)} | {tasks} |"
        )
    runs = plan_rerun.expand(spec)
    counts: dict[str, int] = {}
    for run in runs:
        counts[run["readiness"]] = counts.get(run["readiness"], 0) + 1
    out += [
        "",
        f"Expanded runs: {len(runs)} across {len(spec['models'])} models.",
        "",
        "| Readiness | Runs | Meaning |",
        "|---|---:|---|",
        f"| ready | {counts.get('ready', 0)} | Fits one A10G in BF16 and needs no adapter. |",
        f"| needs-verification | {counts.get('needs-verification', 0)} | Verify vLLM 0.32.0 support for the architecture first. |",
        f"| needs-adapter | {counts.get('needs-adapter', 0)} | BFCL tool-call format or completion-style Indic prompt needs an adapter. |",
        f"| needs-quantization | {counts.get('needs-quantization', 0)} | BF16 is too large for 24GB; use INT4. |",
        f"| needs-multi-gpu | {counts.get('needs-multi-gpu', 0)} | Needs 4x A10G (g5.12xlarge) or INT4. |",
        f"| blocked-gated | {counts.get('blocked-gated', 0)} | HF repo requires access approval and a token. |",
        "",
        "No GPU was launched. This spec is not part of the paper's evidence; it is",
        "retained only so a future matched comparison is reproducible.",
        "",
    ]
    (HERE / "EXTERNAL_TABLES.md").write_text("\n".join(out))
    print("wrote EXTERNAL_TABLES.md")


if __name__ == "__main__":
    main()
