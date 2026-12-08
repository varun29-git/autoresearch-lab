"""Clean 2026 MI300X post-training stack for Spark (~1.57B, untied output head).

Starts directly from the post-SFT / AntiDoom checkpoint (no redundant pre-SFT),
trains seven focused domain specialists with JustRL simplicity + GSPO sequence
clipping + SDPO/RLSD self-distillation + multi-turn agentic harnesses, and fuses
all specialists back into one model via Trust-Region + Representation MOPD.
"""
from __future__ import annotations

EOS_ID = 1
PAD_ID = 2
VOCAB_SIZE = 65536
DOMAINS = (
    "math",
    "science",
    "code",
    "tool_calling",
    "agentic_harness",
    "long_context",
    "indic_if",
)

__all__ = ["EOS_ID", "PAD_ID", "VOCAB_SIZE", "DOMAINS"]
