"""Compatibility entry point for the shared untied-aware Spark sampler.

Projection is implemented once in spark_cpt.rollout, including its host,
static decode, Triton decode and flash-prefill paths. Native ROCm qualification
remains required; this wrapper does not maintain a divergent kernel copy.
"""
from spark_cpt.rollout import Sampler, rollout_attention


class SparkSampler(Sampler):
    """Public specialist sampler name, using the common rollout implementation."""


def build_spark_sampler(model, *, eos_ids=(1,), pad_id=2):
    return SparkSampler(model,eos_ids=eos_ids,pad_id=pad_id)
