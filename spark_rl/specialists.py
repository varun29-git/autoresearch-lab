"""Seven specialist definitions and 7-day (168h) 2x MI300X budget with 10h contingency buffer."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialistSpec:
    name: str
    hours: float
    prompt_budget: int
    group_size: int
    lr: float
    algorithm: str
    use_sdpo: bool
    use_rlsd: bool
    use_popo: bool
    use_forced_close: bool
    length_weight: float
    max_turns: int
    caps: dict[str, int]
    mopd_weight: float
    description: str


SPECIALISTS: dict[str, SpecialistSpec] = {
    "math": SpecialistSpec(
        name="math",
        hours=16.0,
        prompt_budget=12000,
        group_size=8,
        lr=1e-6,
        algorithm="gspo",
        use_sdpo=False,
        use_rlsd=True,
        use_popo=False,
        use_forced_close=True,
        length_weight=0.0,
        max_turns=1,
        caps={"off": 2048, "low": 4096, "high": 12288},
        mopd_weight=1.0,
        description="Olympiad/AIME/DeepMath/DAPO binary-verified math with JustRL+GSPO+RLSD+JET.",
    ),
    "science": SpecialistSpec(
        name="science",
        hours=10.0,
        prompt_budget=7000,
        group_size=8,
        lr=1e-6,
        algorithm="gspo",
        use_sdpo=False,
        use_rlsd=True,
        use_popo=False,
        use_forced_close=True,
        length_weight=0.05,
        max_turns=1,
        caps={"off": 2048, "low": 4096, "high": 8192},
        mopd_weight=0.75,
        description="Non-diamond GPQA, STEM reasoning, and calibrated closed-book abstention (RLSD).",
    ),
    "code": SpecialistSpec(
        name="code",
        hours=16.0,
        prompt_budget=10000,
        group_size=8,
        lr=1e-6,
        algorithm="gspo",
        use_sdpo=False,
        use_rlsd=False,
        use_popo=False,
        use_forced_close=True,
        length_weight=0.1,
        max_turns=1,
        caps={"off": 2048, "low": 4096, "high": 8192},
        mopd_weight=1.0,
        description="Sandboxed Python/unittest execution with GRPO negative advantages, DAPO overlong shaping, and loop penalties.",
    ),
    "tool_calling": SpecialistSpec(
        name="tool_calling",
        hours=12.0,
        prompt_budget=10000,
        group_size=8,
        lr=1e-6,
        algorithm="gspo",
        use_sdpo=True,
        use_rlsd=False,
        use_popo=False,
        use_forced_close=True,
        length_weight=0.1,
        max_turns=1,
        caps={"off": 1536, "low": 3072, "high": 4096},
        mopd_weight=0.9,
        description="Strict XML/JSON <tool_call> schema, argument typing, and SDPO schema diffs.",
    ),
    "agentic_harness": SpecialistSpec(
        name="agentic_harness",
        hours=22.0,
        prompt_budget=3000,
        group_size=6,
        lr=8e-7,
        algorithm="gspo",
        use_sdpo=True,
        use_rlsd=False,
        use_popo=True,
        use_forced_close=False,
        length_weight=0.05,
        max_turns=8,
        caps={"off": 2048, "low": 4096, "high": 8192},
        mopd_weight=1.1,
        description="Live multi-turn CLI/repo & stateful multilingual tool worlds with ReTerm forks + GiGPO + SDPO.",
    ),
    "long_context": SpecialistSpec(
        name="long_context",
        hours=12.0,
        prompt_budget=2500,
        group_size=4,
        lr=7e-7,
        algorithm="gspo",
        use_sdpo=True,
        use_rlsd=False,
        use_popo=False,
        use_forced_close=True,
        length_weight=0.1,
        max_turns=4,
        caps={"off": 2048, "low": 4096, "high": 8192},
        mopd_weight=0.8,
        description="Multi-hop long agent dialogues and evidence tracking inside 16K-32K.",
    ),
    "indic_if": SpecialistSpec(
        name="indic_if",
        hours=12.0,
        prompt_budget=6000,
        group_size=8,
        lr=1e-6,
        algorithm="gspo",
        use_sdpo=True,
        use_rlsd=False,
        use_popo=False,
        use_forced_close=True,
        length_weight=0.1,
        max_turns=1,
        caps={"off": 1536, "low": 3072, "high": 4096},
        mopd_weight=0.95,
        description="7-language Indic reasoning/reading and strict IF rules with decoupled GSPO + SDPO rule diffs.",
    ),
}

SPECIALIST_ORDER = tuple(SPECIALISTS.keys())
SMOKE_HOURS = 6.0
MOPD_HOURS = 36.0
EVAL_EXPORT_HOURS = 16.0
BUFFER_HOURS = 10.0


def specialist_spec(name: str) -> SpecialistSpec:
    if name not in SPECIALISTS:
        raise KeyError(f"Unknown specialist {name!r}; expected one of {list(SPECIALISTS)}")
    return SPECIALISTS[name]


def total_planned_hours() -> float:
    return (
        SMOKE_HOURS
        + sum(s.hours for s in SPECIALISTS.values())
        + MOPD_HOURS
        + EVAL_EXPORT_HOURS
        + BUFFER_HOURS
    )


def mopd_sampling_weights(domains=None) -> dict[str, float]:
    keys = list(domains or SPECIALIST_ORDER)
    # Preserve the approved 20/20/20/20/20 bucket allocation. Tool calling,
    # multi-turn agents and long-context agent tasks share the agentic fifth.
    buckets={k:('agentic' if k in ('tool_calling','agentic_harness','long_context') else k) for k in keys}
    totals={b:sum(specialist_spec(k).mopd_weight for k in keys if buckets[k]==b) for b in set(buckets.values())}
    raw = {k: specialist_spec(k).mopd_weight/totals[buckets[k]] for k in keys}
    total = sum(raw.values()) or 1.0
    return {k: v / total for k, v in raw.items()}
