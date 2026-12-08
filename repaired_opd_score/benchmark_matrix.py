"""Terminus benchmark matrix for the technical report.

Every entry is a spec consumed by ``launch_repaired.render_runner``. The matrix
scores the selected release checkpoint in both thinking-high and non-thinking
modes. Caps follow the reviewed protocol: 32K for the harder math/science
benchmarks, 16K for the standard generation suites, 8K for translation.

Tier 1 is the report headline. Tier 2 is the important remainder. External
judge and Docker benchmarks are deliberately excluded; they need a separate
harness and are listed in ``repaired_opd_score/TO_BE_DONE.md``.
"""
from __future__ import annotations

INDIC = "hi,bn,ta,te,mr,gu,kn"
CONTEXT_TRANSLATION = 8192
CONTEXT_STANDARD = 16384
CONTEXT_HARD = 32768


def _spec(tag, suite, *, cap, thinking, tier, tasks=None, langs=None,
          indic_langs=None, env=None):
    value = dict(tag=tag, suite=suite, cap=cap, thinking=thinking, tier=tier)
    if tasks:
        value["tasks"] = tasks
    if langs:
        value["langs"] = langs
    if indic_langs:
        value["indic_langs"] = indic_langs
    if env:
        value["env"] = env
    return value


def specifications(max_tier=None):
    specs = []

    # ---- English ---------------------------------------------------------
    specs.append(_spec("math500-think", "math", cap=CONTEXT_HARD, thinking="high", tier=1))
    specs.append(_spec("math500-off", "chat", cap=CONTEXT_HARD, thinking="off",
                       tasks="math500", tier=1))
    specs.append(_spec("gsm8k-think", "chat", cap=CONTEXT_STANDARD, thinking="high",
                       tasks="gsm8k_think", tier=1))
    specs.append(_spec("gsm8k-off", "chat", cap=CONTEXT_STANDARD, thinking="off",
                       tasks="gsm8k", tier=1))
    specs.append(_spec("ifeval-think", "chat", cap=CONTEXT_STANDARD, thinking="high",
                       tasks="ifeval", tier=1))
    specs.append(_spec("ifeval-off", "chat", cap=CONTEXT_STANDARD, thinking="off",
                       tasks="ifeval", tier=1))
    specs.append(_spec("ifbench-think", "ifbench_diag", cap=CONTEXT_STANDARD,
                       thinking="high", tier=1,
                       env={"NEED_IFBENCH": "1", "IFBENCH_N": "300",
                            "IFBENCH_CAP": str(CONTEXT_STANDARD)}))
    specs.append(_spec("ifbench-off", "chat", cap=CONTEXT_STANDARD, thinking="off",
                       tasks="ifbench", tier=1, env={"NEED_IFBENCH": "1"}))
    specs.append(_spec("bfcl-think", "bfcl_extra", cap=CONTEXT_STANDARD,
                       thinking="high", tier=1))
    specs.append(_spec("bfcl-off", "chat", cap=CONTEXT_STANDARD, thinking="off",
                       tasks="bfcl_simple", tier=1))
    specs.append(_spec("gpqa-think", "chat", cap=CONTEXT_HARD, thinking="high",
                       tasks="gpqa_diamond", tier=1))
    specs.append(_spec("gpqa-off", "chat", cap=CONTEXT_HARD, thinking="off",
                       tasks="gpqa_diamond", tier=1))
    specs.append(_spec("aime2026-think", "chat", cap=CONTEXT_HARD, thinking="high",
                       tasks="aime2026", tier=2))
    specs.append(_spec("aime2026-off", "chat", cap=CONTEXT_HARD, thinking="off",
                       tasks="aime2026", tier=2))
    specs.append(_spec("code-think", "chat", cap=CONTEXT_STANDARD, thinking="high",
                       tasks="humaneval,mbpp", tier=2))
    specs.append(_spec("code-off", "chat", cap=CONTEXT_STANDARD, thinking="off",
                       tasks="humaneval,mbpp", tier=2))

    # ---- Indic letter-grid MCQ ------------------------------------------
    for task in ("milu", "mmlu_indic", "arc_indic", "belebele_indic",
                 "mmlu_pro_indic", "bhashabench"):
        specs.append(_spec(f"{task}-think", "mmlu", cap=CONTEXT_STANDARD,
                           thinking="high", tier=1, tasks=task, langs=INDIC))
        specs.append(_spec(f"{task}-off", "mmlu", cap=CONTEXT_STANDARD,
                           thinking="off", tier=1, tasks=task, langs=INDIC))

    # ---- Clean Indic suite ----------------------------------------------
    for task, cap, spec_tier in (
        ("indic_arc_challenge", CONTEXT_STANDARD, 1),
        ("indic_humaneval", CONTEXT_STANDARD, 1),
        ("indic_mbpp", CONTEXT_STANDARD, 1),
        ("indic_ifeval", CONTEXT_STANDARD, 1),
        ("indic_jee_bench", CONTEXT_HARD, 1),
        ("indic_gsm8k", CONTEXT_STANDARD, 2),
        ("indic_math_500", CONTEXT_HARD, 2),
        ("indic_aime_2026", CONTEXT_HARD, 2),
        ("indic_gpqa", CONTEXT_HARD, 2),
        ("indic_frontier_math", CONTEXT_HARD, 2),
        ("wmt24pp", CONTEXT_TRANSLATION, 2),
        ("in22_gen", CONTEXT_TRANSLATION, 2),
        ("in22_conv", CONTEXT_TRANSLATION, 2),
    ):
        for thinking in ("high", "off"):
            specs.append(_spec(
                f"{task}-{'think' if thinking == 'high' else 'off'}",
                "clean_indic_suite", cap=cap, thinking=thinking, tier=spec_tier,
                langs=INDIC,
                env={"INDIC_SUITE_TASK": task, "CLEAN_CAP": str(cap),
                     "CLEAN_THINKING": "1" if thinking == "high" else "0"}))

    if max_tier is not None:
        specs = [spec for spec in specs if spec["tier"] <= max_tier]
    return specs


def summary(specs):
    return [dict(tag=spec["tag"], suite=spec["suite"], cap=spec["cap"],
                 thinking=spec["thinking"], tier=spec["tier"],
                 tasks=spec.get("tasks"), langs=spec.get("langs"),
                 env=spec.get("env")) for spec in specs]
