"""Probe tokenizer/chat-template capabilities for the external rerun spec.

Downloads only the small config files, extracts the architecture and the
thinking-related template flags, and writes a compact ``tokenizer_probe.json``.
Raw vendor files are not committed.

Run from the repository root:

    python repaired_opd_score/external/probe_tokenizers.py
"""
from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from fetch_external import MODELS

HERE = Path(__file__).resolve().parent
OUT = HERE / "tokenizer_probe.json"
FLAGS = ("enable_thinking", "reasoning_effort", "low_effort", "preserve_thinking")


def probe(name: str, repo: str) -> dict:
    record: dict = {"model": name, "repo": repo}
    try:
        config_path = hf_hub_download(repo, "config.json", repo_type="model")
        config = json.loads(Path(config_path).read_text())
        record.update({
            "arch": (config.get("architectures") or [None])[0],
            "model_type": config.get("model_type"),
            "hidden_size": config.get("hidden_size"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "vocab_size": config.get("vocab_size"),
        })
    except Exception as error:
        record["config_error"] = f"{type(error).__name__}: {str(error)[:120]}"

    template = None
    try:
        template_path = hf_hub_download(repo, "chat_template.jinja", repo_type="model")
        template = Path(template_path).read_text(errors="replace")
    except Exception:
        try:
            tokenizer_path = hf_hub_download(repo, "tokenizer_config.json", repo_type="model")
            tokenizer = json.loads(Path(tokenizer_path).read_text())
            template = tokenizer.get("chat_template")
        except Exception as error:
            record["tokenizer_error"] = f"{type(error).__name__}: {str(error)[:120]}"

    record["has_chat_template"] = bool(template)
    record["template_flags"] = [flag for flag in FLAGS if template and flag in template]
    record["gated"] = "gated" in record.get("config_error", "").lower() or "gated" in record.get("tokenizer_error", "").lower()
    return record


def main() -> None:
    records = [probe(name, repo) for name, repo in MODELS.items()]
    OUT.write_text(json.dumps({"models": records}, indent=2) + "\n")
    for record in records:
        print(
            f"{record['model']:38s} arch={str(record.get('arch')):38s} "
            f"template={record['has_chat_template']!s:5s} flags={record['template_flags']} "
            f"gated={record['gated']}"
        )
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
