"""Pinned model candidates and the facts required to audit their checkpoints."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from urllib.parse import quote


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    name: str
    repo_id: str
    revision: str
    architecture: str
    checkpoint_filenames: Tuple[str, ...]
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    dtype: str
    hidden_act: str
    fused_qkv: bool
    qk_rms_norm: bool
    embedding_name: str
    output_head_name: str
    output_projection_name: str
    global_layer_indices: Tuple[int, ...] = ()
    local_layer_count: int = 0
    sliding_window: Optional[int] = None

    @property
    def q_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def fused_qkv_size(self) -> int:
        return self.q_size + 2 * self.kv_size

    def resolve_url(self, filename: str) -> str:
        path = quote(filename, safe="/")
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{path}"


CANDIDATES = (
    Candidate(
        candidate_id="A",
        name="Qwen3-1.7B-Base",
        repo_id="Qwen/Qwen3-1.7B-Base",
        revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        architecture="Qwen3ForCausalLM",
        checkpoint_filenames=("model.safetensors",),
        num_hidden_layers=28,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=6144,
        vocab_size=151936,
        tie_word_embeddings=True,
        dtype="BF16",
        hidden_act="silu",
        fused_qkv=False,
        qk_rms_norm=True,
        embedding_name="model.embed_tokens.weight",
        output_head_name="lm_head.weight",
        output_projection_name="o_proj.weight",
    ),
    Candidate(
        candidate_id="B",
        name="Spark-X2.6-1.7B-Base",
        repo_id="XHToken/Spark-X2.6-1.7B-Base",
        revision="b6e9cbe6e41892f2e14bc0eeb5d49c10e951837d",
        architecture="Spark2_5ForCausalLM",
        checkpoint_filenames=(
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ),
        num_hidden_layers=28,
        hidden_size=2048,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        intermediate_size=6656,
        vocab_size=131072,
        tie_word_embeddings=True,
        dtype="BF16",
        hidden_act="gelu",
        fused_qkv=True,
        qk_rms_norm=False,
        embedding_name="model.embedding.weight",
        output_head_name="lm_head.weight",
        output_projection_name="out_proj.weight",
        global_layer_indices=(3, 7, 11, 15, 19, 23, 27),
        local_layer_count=21,
        sliding_window=512,
    ),
    Candidate(
        candidate_id="C",
        name="MiniCPM5-2B-Base",
        repo_id="openbmb/MiniCPM5-2B-Base",
        revision="e09861095569642c3cf632d80e3200ee1d30b547",
        architecture="LlamaForCausalLM",
        checkpoint_filenames=("model.safetensors",),
        num_hidden_layers=42,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=6144,
        vocab_size=130560,
        tie_word_embeddings=False,
        dtype="BF16",
        hidden_act="silu",
        fused_qkv=False,
        qk_rms_norm=False,
        embedding_name="model.embed_tokens.weight",
        output_head_name="lm_head.weight",
        output_projection_name="o_proj.weight",
    ),
)

CANDIDATE_BY_ID: Dict[str, Candidate] = {candidate.candidate_id: candidate for candidate in CANDIDATES}


def get_candidate(candidate_id: str) -> Candidate:
    try:
        return CANDIDATE_BY_ID[candidate_id.upper()]
    except KeyError as exc:
        raise ValueError(f"unknown candidate {candidate_id!r}; expected A, B, or C") from exc
