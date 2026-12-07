"""Download public model cards used for the external comparison table.

Run from the repository root:

    python repaired_opd_score/external/fetch_external.py

The curated numbers live in ``benchmarks.json``. This script only refreshes the
raw README.md files so every number can be traced back to its source.
"""
from __future__ import annotations

from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

MODELS = {
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "gemma-4-e2b-it": "google/gemma-4-E2B-it",
    "ministral-3-3b-instruct-2512": "mistralai/Ministral-3-3B-Instruct-2512",
    "lfm3-1.7b": "LiquidAI/LFM3-1.7B",
    "granite-4.2-3b": "ibm-granite/granite-4.2-3b",
    "mobilellm-r2-2.5b": "facebook/MobileLLM-R2-2.5B",
    "nanbeige4.2-3b": "Nanbeige/Nanbeige4.2-3B",
    "sarvam-1": "sarvamai/sarvam-1",
    "param1-2.9b-instruct": "bharatgenai/Param-1-2.9B-Instruct",
    "param2-17b-a2.4b-thinking": "bharatgenai/Param2-17B-A2.4B-Thinking",
    "sarvam-30b": "sarvamai/sarvam-30b",
    "krutrim-2-instruct": "krutrim-ai-labs/Krutrim-2-instruct",
    "gnani-evon-v3.3-30b-a3b": "gnani/gnani-evon-v3.3-30B-A3B",
    "bharatgpt-3b-indic": "CoRover/BharatGPT-3B-Indic",
    "sarvam-m": "sarvamai/sarvam-m",
    "indicgemma-2b": "Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0",
    "dhir-2b": "zenteiq-ai/Dhir-2B",
    "dhir-5b-a1.7b": "zenteiq-ai/Dhir-5B-A1.7B",
    "minicpm5-2b": "openbmb/MiniCPM5-2B",
    "deepseek-r1-distill-qwen-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "xlam-2-1b-fc-r": "Salesforce/xLAM-2-1b-fc-r",
}


def main() -> None:
    out = Path(__file__).resolve().parent / "model_cards"
    out.mkdir(parents=True, exist_ok=True)
    for name, repo in MODELS.items():
        try:
            path = hf_hub_download(repo, "README.md", repo_type="model")
            shutil.copyfile(path, out / f"{name}.md")
            print(f"ok {name} {Path(path).stat().st_size}")
        except Exception as error:
            print(f"FAIL {name}: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
