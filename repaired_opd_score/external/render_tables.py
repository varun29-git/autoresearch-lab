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
        "",
        render_matrix("Latest general models", GENERAL, GENERAL_COLS, rows, ours,
                      "Ministral 3 3B reports MATH Maj@1 83.0, not MATH-500, so the MATH-500 cell is left blank. "
                      "Our IFBench is the loose metric; strict is 31.0. Our BFCL is v3 multiple/parallel/irrelevance, not v4 overall."),
        render_matrix("Latest Indic models", INDIC, INDIC_COLS, rows, ours,
                      "Sarvam-1 is a base completion model; its only published numbers are MMLU 44.44 and ARC-Challenge 58.50. "
                      "No vendor in this set publishes Belebele, so that column is omitted. Our MMLU-Hi is legacy-assisted and not shown."),
        render_matrix("Specialist upper bounds", SPECIALIST, SPECIALIST_COLS, rows, ours,
                      "DeepSeek-R1-Distill-1.5B reports AIME 2024 28.9, not AIME 2025. xLAM-2-1B shows BFCL v3 only as an image, so no numeric cell is available."),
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
        "## Matched-harness plan",
        "",
        "Rerun these models through the clean harness before claiming a win or loss.",
        "Contexts: MATH-500 32K, other thinking-heavy tasks 16K, code 8K. Greedy",
        "decoding, natural completion, no forced closure, no repetition detector.",
        "",
        "| Priority | Model | Benchmarks | Notes |",
        "|---:|---|---|---|",
        "| 1 | Qwen3.5-2B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Closest general baseline; resolves the 67.8 vs 85.8 MATH conflict. |",
        "| 2 | Gemma 4 E2B it | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Resolves the 77.4 vs 85.4 MATH conflict. |",
        "| 3 | Ministral 3 3B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | No GSM8K in the 2512 card. |",
        "| 4 | LFM3-1.7B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Strong IFEval/IFBench upper bound. |",
        "| 5 | Granite 4.2 3B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Strong IFBench upper bound. |",
        "| 6 | Sarvam-1 2B | MILU, ARC-Indic, Belebele | Base-only; needs a completion-style harness. |",
        "| 7 | Param1 2.9B | MILU, ARC-Indic, Belebele | No MILU/Belebele in the card. |",
        "| 8 | Param2 17B-A2.4B | MILU, ARC-Indic, Belebele | Resolves the 90.1 vs 36.37 ARC-Indic conflict. |",
        "| 9 | Sarvam 30B | MILU, ARC-Indic, Belebele | Larger upper bound; may need quantization or multi-GPU. |",
        "",
        "No GPU has been launched for this plan. The human authorizes paid evaluation",
        "instances; no training and no H100.",
        "",
    ]
    (HERE / "EXTERNAL_TABLES.md").write_text("\n".join(out))
    print("wrote EXTERNAL_TABLES.md")


if __name__ == "__main__":
    main()
