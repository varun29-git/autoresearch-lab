"""Terminus 1.1 joint post-training research package.

Only configuration-light contracts are imported at package import time. Model
weights and GPU runtimes are imported lazily by the corresponding entry points.
"""
from .policy import (
    SCHEMA_VERSION,
    DOMAINS,
    MODES,
    LANGS,
    TARGET_SHARES,
    MODE_SHARES,
    RECIPE,
)

__all__ = [
    "SCHEMA_VERSION",
    "DOMAINS",
    "MODES",
    "LANGS",
    "TARGET_SHARES",
    "MODE_SHARES",
    "RECIPE",
]
