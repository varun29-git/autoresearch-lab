"""Build the external comparison manifest from verified model-card numbers.

Every row in ``EXTERNAL_BENCHMARKS.json`` must be traceable to a fetched
``model_cards/*.md`` file.  Rows that only exist in a third-party summary are
listed under ``excluded_unverified`` instead of being mixed into the manifest.

Run from the repository root:

    python repaired_opd_score/external/build_external.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = HERE / "model_cards"

MODELS = {
    "qwen3.5-2b": {
        "repo": "Qwen/Qwen3.5-2B",
        "params": "2.27B",
        "license": "Apache-2.0",
        "family": "general",
        "card": "qwen3.5-2b.md",
        "url": "https://huggingface.co/Qwen/Qwen3.5-2B",
    },
    "gemma-4-e2b-it": {
        "repo": "google/gemma-4-E2B-it",
        "params": "~2.3B effective / 5.1B total",
        "license": "Gemma terms",
        "family": "general",
        "card": "gemma-4-e2b-it.md",
        "url": "https://huggingface.co/google/gemma-4-E2B-it",
    },
    "ministral-3-3b-instruct-2512": {
        "repo": "mistralai/Ministral-3-3B-Instruct-2512",
        "params": "3B",
        "license": "Apache-2.0",
        "family": "general",
        "card": "ministral-3-3b-instruct-2512.md",
        "url": "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512",
    },
    "lfm3-1.7b": {
        "repo": "LiquidAI/LFM3-1.7B",
        "params": "1.73B",
        "license": "LFM Open License",
        "family": "general",
        "card": "lfm3-1.7b.md",
        "url": "https://huggingface.co/LiquidAI/LFM3-1.7B",
    },
    "granite-4.2-3b": {
        "repo": "ibm-granite/granite-4.2-3b",
        "params": "3B",
        "license": "Apache-2.0",
        "family": "general",
        "card": "granite-4.2-3b.md",
        "url": "https://huggingface.co/ibm-granite/granite-4.2-3b",
    },
    "mobilellm-r2-2.5b": {
        "repo": "facebook/MobileLLM-R2-2.5B",
        "params": "2.5B",
        "license": "FAIR Noncommercial Research License",
        "family": "general",
        "card": "mobilellm-r2-2.5b.md",
        "url": "https://huggingface.co/facebook/MobileLLM-R2-2.5B",
    },
    "nanbeige4.2-3b": {
        "repo": "Nanbeige/Nanbeige4.2-3B",
        "params": "4B total / 3B non-embedding",
        "license": "Apache-2.0",
        "family": "general",
        "card": "nanbeige4.2-3b.md",
        "url": "https://huggingface.co/Nanbeige/Nanbeige4.2-3B",
    },
    "sarvam-1": {
        "repo": "sarvamai/sarvam-1",
        "params": "~2.5B",
        "license": "Sarvam non-commercial",
        "family": "indic",
        "card": "sarvam-1.md",
        "url": "https://huggingface.co/sarvamai/sarvam-1",
    },
    "param1-2.9b-instruct": {
        "repo": "bharatgenai/Param-1-2.9B-Instruct",
        "params": "2.9B",
        "license": "Apache-2.0",
        "family": "indic",
        "card": "param1-2.9b-instruct.md",
        "url": "https://huggingface.co/bharatgenai/Param-1-2.9B-Instruct",
    },
    "param2-17b-a2.4b-thinking": {
        "repo": "bharatgenai/Param2-17B-A2.4B-Thinking",
        "params": "17B total / 2.4B active",
        "license": "BharatGen Non-Commercial",
        "family": "indic",
        "card": "param2-17b-a2.4b-thinking.md",
        "url": "https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking",
    },
    "sarvam-30b": {
        "repo": "sarvamai/sarvam-30b",
        "params": "32B total / 2.4B active",
        "license": "Apache-2.0",
        "family": "indic",
        "card": "sarvam-30b.md",
        "url": "https://huggingface.co/sarvamai/sarvam-30b",
    },
    "krutrim-2-instruct": {
        "repo": "krutrim-ai-labs/Krutrim-2-instruct",
        "params": "12B",
        "license": "Other",
        "family": "indic",
        "card": "krutrim-2-instruct.md",
        "url": "https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct",
    },
    "gnani-evon-v3.3-30b-a3b": {
        "repo": "gnani/gnani-evon-v3.3-30B-A3B",
        "params": "30B total / ~3.5B active",
        "license": "Apache-2.0",
        "family": "indic",
        "card": "gnani-evon-v3.3-30b-a3b.md",
        "url": "https://huggingface.co/gnani/gnani-evon-v3.3-30B-A3B",
    },
    "bharatgpt-3b-indic": {
        "repo": "CoRover/BharatGPT-3B-Indic",
        "params": "3B",
        "license": "Non-commercial",
        "family": "indic",
        "card": "bharatgpt-3b-indic.md",
        "url": "https://huggingface.co/CoRover/BharatGPT-3B-Indic",
    },
    "sarvam-m": {
        "repo": "sarvamai/sarvam-m",
        "params": "24B",
        "license": "Apache-2.0",
        "family": "indic",
        "card": "sarvam-m.md",
        "url": "https://huggingface.co/sarvamai/sarvam-m",
        "published_numbers": False,
    },
    "indicgemma-2b": {
        "repo": "Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0",
        "params": "2B",
        "license": "Gemma terms",
        "family": "indic",
        "card": "indicgemma-2b.md",
        "url": "https://huggingface.co/Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0",
        "published_numbers": False,
    },
    "dhir-2b": {
        "repo": "zenteiq-ai/Dhir-2B",
        "params": "2.03B",
        "license": "Apache-2.0",
        "family": "indic",
        "card": "dhir-2b.md",
        "url": "https://huggingface.co/zenteiq-ai/Dhir-2B",
    },
    "dhir-5b-a1.7b": {
        "repo": "zenteiq-ai/Dhir-5B-A1.7B",
        "params": "5.09B total / 1.79B active",
        "license": "Apache-2.0",
        "family": "indic",
        "card": "dhir-5b-a1.7b.md",
        "url": "https://huggingface.co/zenteiq-ai/Dhir-5B-A1.7B",
    },
    "minicpm5-2b": {
        "repo": "openbmb/MiniCPM5-2B",
        "params": "2B",
        "license": "Apache-2.0",
        "family": "specialist",
        "card": "minicpm5-2b.md",
        "url": "https://huggingface.co/openbmb/MiniCPM5-2B",
    },
    "deepseek-r1-distill-qwen-1.5b": {
        "repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "params": "1.5B",
        "license": "MIT",
        "family": "specialist",
        "card": "deepseek-r1-distill-qwen-1.5b.md",
        "url": "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    },
    "xlam-2-1b-fc-r": {
        "repo": "Salesforce/xLAM-2-1b-fc-r",
        "params": "1B",
        "license": "Research-only",
        "family": "specialist",
        "card": "xlam-2-1b-fc-r.md",
        "url": "https://huggingface.co/Salesforce/xLAM-2-1b-fc-r",
    },
}

# Benchmarks that exist in our clean suite.  Published values for these are
# protocol-mismatched until we rerun the model ourselves.
OUR_SUITE = {
    "math500",
    "gsm8k",
    "ifeval",
    "ifbench",
    "bfcl_v3",
    "bfcl_v3_categories",
    "milu",
    "arc_indic",
    "belebele",
}

# (model, benchmark, metric, score, protocol, source_card, notes)
# source_card is the card that actually contains the number.  A comparison
# table inside another model's card is still a card-traceable source, but the
# protocol is the table owner's, not the model vendor's.
ROWS = [
    # ---- Qwen3.5-2B -------------------------------------------------------
    ("qwen3.5-2b", "mmlu_pro", "accuracy", 66.5, "Qwen card, thinking mode", "qwen3.5-2b.md", "Vendor table."),
    ("qwen3.5-2b", "mmlu_redux", "accuracy", 79.6, "Qwen card, thinking mode", "qwen3.5-2b.md", "Vendor table."),
    ("qwen3.5-2b", "gpqa", "accuracy", 51.6, "Qwen card, thinking mode", "qwen3.5-2b.md", "Vendor table."),
    ("qwen3.5-2b", "ifeval", "accuracy", 78.6, "Qwen card, thinking mode", "qwen3.5-2b.md", "Vendor table."),
    ("qwen3.5-2b", "ifbench", "accuracy", 41.3, "Qwen card, thinking mode", "qwen3.5-2b.md", "Vendor table."),
    ("qwen3.5-2b", "bfcl_v4", "accuracy", 43.6, "Qwen card, thinking mode", "qwen3.5-2b.md", "BFCL v4 overall, not our v3 categories."),
    ("qwen3.5-2b", "mmmu", "accuracy", 63.1, "Qwen card, thinking mode", "qwen3.5-2b.md", "Multilingual MMLU (MMMLU)."),
    ("qwen3.5-2b", "mmlu_pro", "accuracy", 55.3, "Qwen card, non-thinking mode", "qwen3.5-2b.md", "Same card, non-thinking row."),
    ("qwen3.5-2b", "ifeval", "accuracy", 61.2, "Qwen card, non-thinking mode", "qwen3.5-2b.md", "Same card, non-thinking row."),
    ("qwen3.5-2b", "mmmu", "accuracy", 56.9, "Qwen card, non-thinking mode", "qwen3.5-2b.md", "Same card, non-thinking row."),
    ("qwen3.5-2b", "math500", "accuracy", 67.8, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("qwen3.5-2b", "gsm8k", "accuracy", 76.2, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("qwen3.5-2b", "mmlu", "accuracy", 65.9, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("qwen3.5-2b", "gpqa", "accuracy", 51.5, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("qwen3.5-2b", "bfcl_v4", "accuracy", 48.9, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("qwen3.5-2b", "math500", "accuracy", 85.8, "MiniCPM5-2B comparison table; decoding/context not stated", "minicpm5-2b.md", "Third-party table inside OpenBMB card; conflicts with 67.8."),
    ("qwen3.5-2b", "aime2025", "accuracy", 29.6, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("qwen3.5-2b", "aime2026", "accuracy", 29.0, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("qwen3.5-2b", "ifbench", "accuracy", 46.0, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table; conflicts with 41.3."),
    ("qwen3.5-2b", "ifeval", "accuracy", 77.5, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("qwen3.5-2b", "mmlu_pro", "accuracy", 64.3, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table; conflicts with 66.5."),
    ("qwen3.5-2b", "mmlu_redux", "accuracy", 80.0, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("qwen3.5-2b", "gpqa", "accuracy", 45.6, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table; conflicts with 51.6."),
    ("qwen3.5-2b", "bfcl_v4", "accuracy", 43.6, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),

    # ---- Gemma 4 E2B it ---------------------------------------------------
    ("gemma-4-e2b-it", "mmlu_pro", "accuracy", 60.0, "Gemma card", "gemma-4-e2b-it.md", "Vendor table."),
    ("gemma-4-e2b-it", "aime2026", "accuracy", 37.5, "Gemma card, no tools", "gemma-4-e2b-it.md", "Vendor table."),
    ("gemma-4-e2b-it", "gpqa", "accuracy", 43.4, "Gemma card", "gemma-4-e2b-it.md", "Vendor table."),
    ("gemma-4-e2b-it", "mmmu", "accuracy", 67.4, "Gemma card", "gemma-4-e2b-it.md", "MMMLU."),
    ("gemma-4-e2b-it", "math500", "accuracy", 77.4, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("gemma-4-e2b-it", "gsm8k", "accuracy", 90.1, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("gemma-4-e2b-it", "mmlu", "accuracy", 58.1, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("gemma-4-e2b-it", "gpqa", "accuracy", 44.4, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("gemma-4-e2b-it", "bfcl_v4", "accuracy", 41.9, "MobileLLM-R2 comparison table; decoding/context not stated", "mobilellm-r2-2.5b.md", "Third-party table inside Meta card."),
    ("gemma-4-e2b-it", "math500", "accuracy", 85.4, "MiniCPM5-2B comparison table; decoding/context not stated", "minicpm5-2b.md", "Third-party table; conflicts with 77.4."),
    ("gemma-4-e2b-it", "aime2025", "accuracy", 31.7, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("gemma-4-e2b-it", "aime2026", "accuracy", 39.8, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("gemma-4-e2b-it", "ifbench", "accuracy", 25.7, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("gemma-4-e2b-it", "ifeval", "accuracy", 31.4, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("gemma-4-e2b-it", "mmlu_pro", "accuracy", 56.0, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table; conflicts with 60.0."),
    ("gemma-4-e2b-it", "mmlu_redux", "accuracy", 71.8, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("gemma-4-e2b-it", "gpqa", "accuracy", 43.3, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table."),
    ("gemma-4-e2b-it", "bfcl_v4", "accuracy", 36.6, "MiniCPM5-2B comparison table", "minicpm5-2b.md", "Third-party table; conflicts with 41.9."),

    # ---- Ministral 3 3B Instruct 2512 ------------------------------------
    ("ministral-3-3b-instruct-2512", "aime25", "accuracy", 72.1, "Mistral card, 0.721", "ministral-3-3b-instruct-2512.md", "Vendor table."),
    ("ministral-3-3b-instruct-2512", "aime24", "accuracy", 77.5, "Mistral card, 0.775", "ministral-3-3b-instruct-2512.md", "Vendor table."),
    ("ministral-3-3b-instruct-2512", "gpqa", "accuracy", 53.4, "Mistral card, 0.534", "ministral-3-3b-instruct-2512.md", "Vendor table."),
    ("ministral-3-3b-instruct-2512", "livecodebench", "accuracy", 54.8, "Mistral card, 0.548", "ministral-3-3b-instruct-2512.md", "Vendor table."),
    ("ministral-3-3b-instruct-2512", "arena_hard", "score", 30.5, "Mistral card, 0.305", "ministral-3-3b-instruct-2512.md", "Vendor table."),
    ("ministral-3-3b-instruct-2512", "wildbench", "score", 56.8, "Mistral card", "ministral-3-3b-instruct-2512.md", "Vendor table."),
    ("ministral-3-3b-instruct-2512", "math_maj1", "accuracy", 83.0, "Mistral card, MATH Maj@1, 0.830", "ministral-3-3b-instruct-2512.md", "Labeled MATH Maj@1, not MATH-500."),
    ("ministral-3-3b-instruct-2512", "mmlu", "accuracy", 70.7, "Mistral card, MMLU 5-shot, 0.707", "ministral-3-3b-instruct-2512.md", "Base-model 5-shot table."),
    ("ministral-3-3b-instruct-2512", "mmlu_redux", "accuracy", 73.5, "Mistral card, MMLU Redux 5-shot, 0.735", "ministral-3-3b-instruct-2512.md", "Base-model 5-shot table."),
    ("ministral-3-3b-instruct-2512", "multilingual_mmlu", "accuracy", 65.2, "Mistral card, 0.652", "ministral-3-3b-instruct-2512.md", "Base-model table."),

    # ---- LFM3-1.7B --------------------------------------------------------
    ("lfm3-1.7b", "bfcl_v4", "accuracy", 71.39, "Liquid AI card", "lfm3-1.7b.md", "Vendor table."),
    ("lfm3-1.7b", "ifeval", "accuracy", 96.66, "Liquid AI card", "lfm3-1.7b.md", "Vendor table."),
    ("lfm3-1.7b", "ifbench", "accuracy", 73.03, "Liquid AI card", "lfm3-1.7b.md", "Vendor table."),
    ("lfm3-1.7b", "gpqa", "accuracy", 63.37, "Liquid AI card", "lfm3-1.7b.md", "Vendor table."),

    # ---- Granite 4.2 3B ---------------------------------------------------
    ("granite-4.2-3b", "bfcl_v4", "accuracy", 52.41, "IBM card", "granite-4.2-3b.md", "Vendor table."),
    ("granite-4.2-3b", "aime25", "accuracy", 78.33, "IBM card", "granite-4.2-3b.md", "Vendor table."),
    ("granite-4.2-3b", "gpqa", "accuracy", 54.80, "IBM card", "granite-4.2-3b.md", "Vendor table."),
    ("granite-4.2-3b", "mmlu_pro", "accuracy", 67.84, "IBM card", "granite-4.2-3b.md", "Vendor table."),
    ("granite-4.2-3b", "ifbench", "accuracy", 74.33, "IBM card, prompt", "granite-4.2-3b.md", "Vendor table."),

    # ---- MobileLLM-R2-2.5B ------------------------------------------------
    ("mobilellm-r2-2.5b", "math500", "accuracy", 91.0, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "gsm8k", "accuracy", 91.9, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "mmlu", "accuracy", 56.5, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "gpqa", "accuracy", 45.2, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "bfcl_v4", "accuracy", 50.6, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "bfcl_parity", "accuracy", 77.5, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "humaneval", "pass@1", 69.5, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),
    ("mobilellm-r2-2.5b", "mbpp", "pass@1", 49.6, "Meta card", "mobilellm-r2-2.5b.md", "Vendor table."),

    # ---- Nanbeige4.2-3B ---------------------------------------------------
    ("nanbeige4.2-3b", "gpqa", "accuracy", 87.4, "Nanbeige card", "nanbeige4.2-3b.md", "Vendor table; unusually high for 3B, treat with caution."),
    ("nanbeige4.2-3b", "ifbench", "accuracy", 54.6, "Nanbeige card, IF-Bench", "nanbeige4.2-3b.md", "Vendor table."),
    ("nanbeige4.2-3b", "hmmt_feb2026", "accuracy", 82.8, "Nanbeige card", "nanbeige4.2-3b.md", "Vendor table."),
    ("nanbeige4.2-3b", "livecodebench_v6", "accuracy", 72.5, "Nanbeige card", "nanbeige4.2-3b.md", "Vendor table."),
    ("nanbeige4.2-3b", "swe_bench_verified", "accuracy", 63.6, "Nanbeige card", "nanbeige4.2-3b.md", "Vendor table."),
    ("nanbeige4.2-3b", "terminal_bench_2", "accuracy", 44.1, "Nanbeige card", "nanbeige4.2-3b.md", "Vendor table."),
    ("nanbeige4.2-3b", "gdpval", "score", 74.3, "Nanbeige card", "nanbeige4.2-3b.md", "Vendor table."),

    # ---- Sarvam-1 (base completion) --------------------------------------
    ("sarvam-1", "mmlu", "accuracy", 44.44, "Sarvam card, translated academic, zero-shot", "sarvam-1.md", "Base completion model."),
    ("sarvam-1", "arc_challenge", "accuracy", 58.50, "Sarvam card, translated academic, zero-shot", "sarvam-1.md", "Base completion model."),
    ("sarvam-1", "triviaqa", "accuracy", 90.62, "Sarvam card, translated academic, zero-shot", "sarvam-1.md", "Base completion model."),
    ("sarvam-1", "boolq", "accuracy", 80.68, "Sarvam card, translated academic, zero-shot", "sarvam-1.md", "Base completion model."),

    # ---- Param1-2.9B-Instruct --------------------------------------------
    ("param1-2.9b-instruct", "arc_challenge", "accuracy", 46.7, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "arc_easy", "accuracy", 74.6, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "hellaswag", "accuracy", 71.4, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "hellaswag_hi", "accuracy", 44.1, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "mmlu_en", "accuracy", 41.4, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "mmlu_hi", "accuracy", 30.7, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "piqa", "accuracy", 79.3, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "triviaqa", "accuracy", 38.5, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "truthfulqa_mc1", "accuracy", 28.0, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "truthfulqa_mc2", "accuracy", 43.8, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "boolq", "accuracy", 70.6, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "rte", "accuracy", 62.5, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "wic", "accuracy", 49.5, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),
    ("param1-2.9b-instruct", "multirc", "accuracy", 56.9, "BharatGen card, zero-shot", "param1-2.9b-instruct.md", "Vendor table."),

    # ---- Param2-17B-A2.4B-Thinking ---------------------------------------
    ("param2-17b-a2.4b-thinking", "arc_challenge", "accuracy", 56.83, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "arc_easy", "accuracy", 77.69, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "hellaswag", "accuracy", 77.43, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "mmlu", "accuracy", 57.79, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "gsm8k", "accuracy", 57.32, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "mathqa", "accuracy", 40.23, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "humaneval", "pass@1", 36.59, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "mbpp", "pass@1", 47.0, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "triviaqa", "accuracy", 54.64, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "logiqa", "accuracy", 52.35, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "winogrande", "accuracy", 67.96, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "truthfulqa", "accuracy", 46.42, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "ifeval", "accuracy", 34.05, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "sanskriti", "accuracy", 88.6, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "arc_challenge_indic", "accuracy", 90.1, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Conflicts with a BharatGen blog value of 36.37 under a different setting."),
    ("param2-17b-a2.4b-thinking", "triviaqa_indic", "accuracy", 84.14, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "indic_boolq", "accuracy", 87.7, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "hellaswag_hi", "accuracy", 64.1, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),
    ("param2-17b-a2.4b-thinking", "mmlu_hi", "accuracy", 64.1, "BharatGen card", "param2-17b-a2.4b-thinking.md", "Vendor table."),

    # ---- Sarvam-30B -------------------------------------------------------
    ("sarvam-30b", "math500", "accuracy", 97.0, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "humaneval", "pass@1", 92.1, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "mbpp", "pass@1", 92.7, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "livecodebench_v6", "accuracy", 70.0, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "mmlu", "accuracy", 85.1, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "mmlu_pro", "accuracy", 80.0, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "milu", "accuracy", 76.8, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "arena_hard_v2", "score", 49.0, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "writing_bench", "score", 78.7, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "gpqa", "accuracy", 66.5, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "aime25", "accuracy", 88.3, "Sarvam card, with tools 96.7", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "hmmt_feb25", "accuracy", 73.3, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "hmmt_nov25", "accuracy", 74.2, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "beyond_aime", "accuracy", 58.3, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "browsecomp", "accuracy", 35.5, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "swe_bench_verified", "accuracy", 34.0, "Sarvam card", "sarvam-30b.md", "Vendor table."),
    ("sarvam-30b", "tau2", "score", 45.7, "Sarvam card", "sarvam-30b.md", "Vendor table."),

    # ---- Krutrim-2-12B ----------------------------------------------------
    ("krutrim-2-instruct", "hellaswag", "accuracy", 83.0, "Krutrim card, 0.83", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "winogrande", "accuracy", 77.0, "Krutrim card, 0.77", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "openbookqa", "accuracy", 49.0, "Krutrim card, 0.49", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "commonsenseqa", "accuracy", 74.0, "Krutrim card, 0.74", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "truthfulqa", "accuracy", 59.0, "Krutrim card, 0.59", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "mmlu", "accuracy", 63.0, "Krutrim card, MMLU 5-shot, 0.63", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "triviaqa", "accuracy", 62.0, "Krutrim card, 0.62", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "naturalquestions", "accuracy", 26.0, "Krutrim card, 0.26", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "gsm8k", "accuracy", 71.0, "Krutrim card, 0.71", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "arc_challenge", "accuracy", 60.0, "Krutrim card, 0.60", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "arc_easy", "accuracy", 82.0, "Krutrim card, 0.82", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "humaneval_pass10", "pass@10", 80.0, "Krutrim card, 0.80", "krutrim-2-instruct.md", "Pass@10, not Pass@1."),
    ("krutrim-2-instruct", "ifeval", "accuracy", 73.0, "Krutrim card, 0.73", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "indicsentiment", "accuracy", 95.0, "Krutrim card, 0.95", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "indiccopa", "accuracy", 80.0, "Krutrim card, 0.80", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "indicxparaphrase", "accuracy", 88.0, "Krutrim card, 0.88", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "indicxnli", "accuracy", 55.0, "Krutrim card, 0.55", "krutrim-2-instruct.md", "Vendor table."),
    ("krutrim-2-instruct", "indicqa", "bertscore", 91.0, "Krutrim card, 0.91", "krutrim-2-instruct.md", "BERTScore, not accuracy."),
    ("krutrim-2-instruct", "crosssumin", "chrf++", 21.0, "Krutrim card, 0.21", "krutrim-2-instruct.md", "chrF++, not accuracy."),
    ("krutrim-2-instruct", "floresin_xx_en", "chrf++", 58.0, "Krutrim card, 0.58", "krutrim-2-instruct.md", "chrF++, not accuracy."),
    ("krutrim-2-instruct", "floresin_en_xx", "chrf++", 48.0, "Krutrim card, 0.48", "krutrim-2-instruct.md", "chrF++, not accuracy."),
    ("krutrim-2-instruct", "in22_xx_en", "chrf++", 57.0, "Krutrim card, 0.57", "krutrim-2-instruct.md", "chrF++, not accuracy."),
    ("krutrim-2-instruct", "in22_en_xx", "chrf++", 45.0, "Krutrim card, 0.45", "krutrim-2-instruct.md", "chrF++, not accuracy."),

    # ---- Gnani Evon v3.3 30B A3B -----------------------------------------
    ("gnani-evon-v3.3-30b-a3b", "milu", "accuracy", 78.74, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "Vendor table."),
    ("gnani-evon-v3.3-30b-a3b", "indicmmlu_pro", "accuracy", 68.79, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "Vendor table."),
    ("gnani-evon-v3.3-30b-a3b", "bharatmath", "accuracy", 73.97, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "Vendor table."),
    ("gnani-evon-v3.3-30b-a3b", "xquad_in", "f1", 64.59, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "F1, not accuracy."),
    ("gnani-evon-v3.3-30b-a3b", "xorqa_in", "f1", 41.83, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "F1, not accuracy."),
    ("gnani-evon-v3.3-30b-a3b", "flores_in", "chrf++", 34.52, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "chrF++, not accuracy."),
    ("gnani-evon-v3.3-30b-a3b", "crosssum_in", "chrf", 4.67, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "chrF, not accuracy."),
    ("gnani-evon-v3.3-30b-a3b", "indicifeval_trans", "prompt_strict", 47.45, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "Prompt-strict."),
    ("gnani-evon-v3.3-30b-a3b", "indicifeval_ground", "prompt_strict", 28.66, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "Prompt-strict."),
    ("gnani-evon-v3.3-30b-a3b", "indicsafe5", "accuracy", 86.50, "Gnani card", "gnani-evon-v3.3-30b-a3b.md", "Vendor table."),

    # ---- BharatGPT-3B-Indic ----------------------------------------------
    ("bharatgpt-3b-indic", "mmlu", "accuracy", 52.90, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "agieval", "accuracy", 30.40, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "hellaswag", "accuracy", 67.60, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "piqa", "accuracy", 75.70, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "winogrande", "accuracy", 64.80, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "boolq", "accuracy", 78.70, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "arc_easy", "accuracy", 73.40, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "arc_challenge", "accuracy", 42.90, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "gsm8k", "accuracy", 31.40, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "truthfulqa", "accuracy", 44.70, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "toxigen", "accuracy", 52.60, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "winogender", "accuracy", 56.70, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "crows_pairs", "accuracy", 54.00, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "bbq", "accuracy", 79.80, "CoRover card", "bharatgpt-3b-indic.md", "Vendor table."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_hi", "accuracy", 30.6, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_bn", "accuracy", 26.8, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_ta", "accuracy", 26.9, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_te", "accuracy", 25.6, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_mr", "accuracy", 28.1, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_gu", "accuracy", 25.6, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),
    ("bharatgpt-3b-indic", "multilingual_mmlu_kn", "accuracy", 27.5, "CoRover card", "bharatgpt-3b-indic.md", "BharatGPT-3B-Indic column."),

    # ---- Dhīr 2B (ZenteiQ) ------------------------------------------------
    ("dhir-2b", "belebele", "accuracy", 53.6, "ZenteiQ card, 20 languages", "dhir-2b.md", "Vendor table."),
    ("dhir-2b", "ifeval", "strict", 70.4, "ZenteiQ card, English strict", "dhir-2b.md", "Vendor table."),
    ("dhir-2b", "gsm8k", "accuracy", 61.3, "ZenteiQ card, English", "dhir-2b.md", "Vendor table."),
    ("dhir-2b", "bfcl_v3", "accuracy", 72.4, "ZenteiQ card, BFCL v3 AST checker", "dhir-2b.md", "Vendor table."),
    ("dhir-2b", "humaneval_mbpp", "pass@1", 45.1, "ZenteiQ card, combined", "dhir-2b.md", "Combined MBPP + HumanEval."),
    ("dhir-2b", "indiccopa", "accuracy", 64.1, "ZenteiQ card, 19 languages", "dhir-2b.md", "Vendor table."),
    ("dhir-2b", "xnli", "accuracy", 44.6, "ZenteiQ card", "dhir-2b.md", "Vendor table."),
    ("dhir-2b", "flores", "chrf", 50.8, "ZenteiQ card, 24 directions", "dhir-2b.md", "chrF, not accuracy."),
    ("dhir-2b", "crosssum", "chrf", 19.0, "ZenteiQ card, 13 languages", "dhir-2b.md", "chrF, not accuracy."),
    ("dhir-2b", "indicqa", "f1", 60.7, "ZenteiQ card, 11 languages", "dhir-2b.md", "Token F1, not accuracy."),
    ("dhir-2b", "xquad_in", "f1", 60.3, "ZenteiQ card, 13 languages", "dhir-2b.md", "Token F1, not accuracy."),
    ("dhir-2b", "xorqa_in", "f1", 34.3, "ZenteiQ card, 13 languages", "dhir-2b.md", "Token F1, not accuracy."),
    ("dhir-2b", "indicsentiment", "accuracy", 95.9, "ZenteiQ card, 14 languages", "dhir-2b.md", "Vendor table."),

    # ---- Dhīr 5B MoE (ZenteiQ) -------------------------------------------
    ("dhir-5b-a1.7b", "belebele", "accuracy", 60.1, "ZenteiQ card, 20 languages", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "include", "accuracy", 40.0, "ZenteiQ card", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "milu", "accuracy", 41.6, "ZenteiQ card", "dhir-5b-a1.7b.md", "Protocol not stated."),
    ("dhir-5b-a1.7b", "ifeval", "strict", 70.6, "ZenteiQ card, English strict", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "gsm8k", "accuracy", 70.8, "ZenteiQ card, English", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "mgsm", "accuracy", 45.6, "ZenteiQ card, Indian languages", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "bfcl_v3", "accuracy", 76.3, "ZenteiQ card, BFCL v3 AST checker", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "humaneval_mbpp", "pass@1", 56.5, "ZenteiQ card, combined", "dhir-5b-a1.7b.md", "Combined MBPP + HumanEval."),
    ("dhir-5b-a1.7b", "indiccopa", "accuracy", 62.8, "ZenteiQ card, 19 languages", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "xstorycloze", "accuracy", 68.3, "ZenteiQ card", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "flores", "chrf", 50.0, "ZenteiQ card, 24 directions", "dhir-5b-a1.7b.md", "chrF, not accuracy."),
    ("dhir-5b-a1.7b", "crosssum", "chrf", 18.5, "ZenteiQ card, 13 languages", "dhir-5b-a1.7b.md", "chrF, not accuracy."),
    ("dhir-5b-a1.7b", "indicsentiment", "accuracy", 96.1, "ZenteiQ card, 14 languages", "dhir-5b-a1.7b.md", "Vendor table."),
    ("dhir-5b-a1.7b", "xquad_in", "f1", 45.3, "ZenteiQ card, 13 languages", "dhir-5b-a1.7b.md", "Token F1, not accuracy."),
    ("dhir-5b-a1.7b", "xorqa_in", "f1", 26.7, "ZenteiQ card, 13 languages", "dhir-5b-a1.7b.md", "Token F1, not accuracy."),

    # ---- MiniCPM5-2B ------------------------------------------------------
    ("minicpm5-2b", "math500", "accuracy", 94.6, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "aime2025", "accuracy", 86.5, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "aime2026", "accuracy", 86.5, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "ifbench", "accuracy", 66.3, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "ifeval", "accuracy", 86.7, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "mmlu_pro", "accuracy", 70.8, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "mmlu_redux", "accuracy", 84.7, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "gpqa", "accuracy", 70.2, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "supergpqa", "accuracy", 40.8, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "bfcl_v4", "accuracy", 66.6, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),
    ("minicpm5-2b", "qwenclaw", "score", 42.9, "OpenBMB card", "minicpm5-2b.md", "Vendor table."),

    # ---- DeepSeek-R1-Distill-Qwen-1.5B -----------------------------------
    ("deepseek-r1-distill-qwen-1.5b", "aime2024", "pass@1", 28.9, "DeepSeek card", "deepseek-r1-distill-qwen-1.5b.md", "Vendor table."),
    ("deepseek-r1-distill-qwen-1.5b", "aime2024_cons64", "cons@64", 52.7, "DeepSeek card", "deepseek-r1-distill-qwen-1.5b.md", "Vendor table."),
    ("deepseek-r1-distill-qwen-1.5b", "math500", "pass@1", 83.9, "DeepSeek card", "deepseek-r1-distill-qwen-1.5b.md", "Vendor table."),
    ("deepseek-r1-distill-qwen-1.5b", "gpqa", "pass@1", 33.8, "DeepSeek card", "deepseek-r1-distill-qwen-1.5b.md", "Vendor table."),
    ("deepseek-r1-distill-qwen-1.5b", "livecodebench", "pass@1", 16.9, "DeepSeek card", "deepseek-r1-distill-qwen-1.5b.md", "Vendor table."),
    ("deepseek-r1-distill-qwen-1.5b", "codeforces_rating", "rating", 954, "DeepSeek card", "deepseek-r1-distill-qwen-1.5b.md", "Rating, not accuracy."),
]

OURS = {
    "name": "AntiDoom-repaired OPD release",
    "params": "1.57B",
    "protocol": "clean-v1: natural completion primary, no forced closure, no repetition detector, full denominator, greedy unless stated",
    "results": {
        "math500": {"raw": 58.4, "stop_gated": 56.2, "completion": 79.2, "protocol": "500 problems, greedy, 32K context"},
        "gsm8k": {"raw": 83.02, "stop_gated": 82.87, "completion": 95.60, "protocol": "greedy, 16K context"},
        "ifeval": {"strict": 79.11, "stop_gated": 76.71, "completion": 89.46, "protocol": "541 prompts, greedy, 16K context"},
        "ifbench": {"loose": 36.0, "strict": 31.0, "stop_gated": 28.0, "completion": 71.0, "protocol": "300 prompts, greedy, 16K context"},
        "bfcl_v3_categories": {"raw": 82.19, "stop_gated": 82.03, "completion": 99.84, "protocol": "640 examples: multiple/parallel/irrelevance, official AST checker, 16K context"},
        "sampled_math": {"raw": 54.25, "stop_gated": 51.0, "any_at_4": 63.0, "protocol": "sampled, 16K context"},
        "milu": {"pooled": 51.84, "protocol": "hi,bn,ta,te,mr,gu,kn; 5-shot generation, greedy, 16K context"},
        "arc_indic": {"pooled": 71.30, "protocol": "hi,bn,ta,te,mr,gu,kn; 5-shot generation, greedy, 16K context"},
        "belebele": {"pooled": 75.70, "protocol": "hi,bn,ta,te,mr,gu,kn; 0-shot generation, greedy, 16K context"},
        "indic_arc_challenge": {"pooled": 84.36, "protocol": "hi,bn,ta,te,mr,gu,kn; 5-shot generation, greedy, 16K context"},
        "indic_aime_2026": {"pooled": 9.52, "protocol": "hi,bn,ta,te,mr,gu,kn; 30 problems per language, greedy, 16K context"},
        "indic_humaneval": {"pooled": 61.50, "protocol": "hi,bn,ta,te,mr,gu,kn; 164 problems per language, greedy, 16K context"},
        "indic_mbpp": {"pooled": 50.47, "protocol": "mr,gu,kn only; 500 problems per language, greedy, 16K context; Shard A pending"},
    },
    "baseline_indic": {
        "arc_indic_shard_b": {
            "pooled": 75.74,
            "langs": "mr,gu,kn",
            "n": 3450,
            "protocol": "5-shot generation, greedy, 16K context",
        },
        "note": "Only ARC-Indic Shard B is complete for the baseline; the other Indic baseline cells are pending.",
    },
    "legacy_not_clean": {
        "mmlu_indic_7lang": 54.39,
        "mmlu_pro_indic_7lang": 45.07,
        "note": "Legacy assisted protocol; not a clean MMLU result and not used in the external comparison.",
    },
}

CONFLICTS = [
    {
        "model": "qwen3.5-2b",
        "benchmark": "math500",
        "values": [67.8, 85.8],
        "sources": ["mobilellm-r2-2.5b.md", "minicpm5-2b.md"],
        "spread": 18.0,
        "note": "Same model and benchmark, 18-point spread across two third-party tables. Protocol is not stated in either.",
    },
    {
        "model": "gemma-4-e2b-it",
        "benchmark": "math500",
        "values": [77.4, 85.4],
        "sources": ["mobilellm-r2-2.5b.md", "minicpm5-2b.md"],
        "spread": 8.0,
        "note": "Same model and benchmark, 8-point spread across two third-party tables.",
    },
    {
        "model": "qwen3.5-2b",
        "benchmark": "ifbench",
        "values": [41.3, 46.0],
        "sources": ["qwen3.5-2b.md", "minicpm5-2b.md"],
        "spread": 4.7,
        "note": "Vendor thinking-mode value vs third-party table.",
    },
    {
        "model": "qwen3.5-2b",
        "benchmark": "ifeval",
        "values": [78.6, 77.5, 61.2],
        "sources": ["qwen3.5-2b.md", "minicpm5-2b.md", "qwen3.5-2b.md"],
        "spread": 17.4,
        "note": "Thinking mode, third-party table, and non-thinking mode.",
    },
    {
        "model": "qwen3.5-2b",
        "benchmark": "mmlu_pro",
        "values": [66.5, 64.3, 55.3],
        "sources": ["qwen3.5-2b.md", "minicpm5-2b.md", "qwen3.5-2b.md"],
        "spread": 11.2,
        "note": "Thinking mode, third-party table, and non-thinking mode.",
    },
    {
        "model": "qwen3.5-2b",
        "benchmark": "gpqa",
        "values": [51.6, 51.5, 45.6],
        "sources": ["qwen3.5-2b.md", "mobilellm-r2-2.5b.md", "minicpm5-2b.md"],
        "spread": 6.0,
        "note": "Vendor thinking mode and two third-party tables.",
    },
    {
        "model": "gemma-4-e2b-it",
        "benchmark": "gpqa",
        "values": [43.4, 44.4, 43.3],
        "sources": ["gemma-4-e2b-it.md", "mobilellm-r2-2.5b.md", "minicpm5-2b.md"],
        "spread": 1.1,
        "note": "Close across three sources.",
    },
    {
        "model": "gemma-4-e2b-it",
        "benchmark": "mmlu_pro",
        "values": [60.0, 56.0],
        "sources": ["gemma-4-e2b-it.md", "minicpm5-2b.md"],
        "spread": 4.0,
        "note": "Vendor card vs third-party table.",
    },
    {
        "model": "gemma-4-e2b-it",
        "benchmark": "bfcl_v4",
        "values": [41.9, 36.6],
        "sources": ["mobilellm-r2-2.5b.md", "minicpm5-2b.md"],
        "spread": 5.3,
        "note": "Two third-party tables.",
    },
    {
        "model": "param2-17b-a2.4b-thinking",
        "benchmark": "arc_challenge_indic",
        "values": [90.1, 36.37],
        "sources": ["param2-17b-a2.4b-thinking.md", "BharatGen blog (not fetched)"],
        "spread": 53.73,
        "note": "Model card vs blog under a different setting. Treat as unresolved.",
    },
]

EXCLUDED_UNVERIFIED = [
    {
        "model": "nanbeige4.2-3b",
        "benchmark": "gpqa",
        "claimed": 53.3,
        "reason": "Card reports GPQA-Diamond 87.4, not 53.3.",
    },
    {
        "model": "nanbeige4.2-3b",
        "benchmark": "ifeval",
        "claimed": 76.4,
        "reason": "Card reports IF-Bench 54.6; no IFEval number.",
    },
    {
        "model": "nanbeige4.2-3b",
        "benchmark": "mmlu_pro",
        "claimed": 63.8,
        "reason": "Not present in the card.",
    },
    {
        "model": "nanbeige4.2-3b",
        "benchmark": "gsm8k",
        "claimed": 92.7,
        "reason": "Not present in the card.",
    },
    {
        "model": "gemma-4-e2b-it",
        "benchmark": "ifbench",
        "claimed": 54.0,
        "reason": "Aggregator estimate, not a model-card measurement. MiniCPM5 table reports 25.7.",
    },
    {
        "model": "sarvam-1",
        "benchmark": "milu",
        "claimed": 28.63,
        "reason": "Not in the model card; third-party re-run without a fetched source.",
    },
    {
        "model": "xlam-2-1b-fc-r",
        "benchmark": "bfcl_v4",
        "claimed": 30.44,
        "reason": "Not in the model card; card shows BFCL v3 only as an image.",
    },
    {
        "model": "lfm3-1.7b",
        "benchmark": "mmlu_pro",
        "claimed": 78.0,
        "reason": "Aggregator estimate, not a model-card measurement.",
    },
]


def comparability(benchmark: str) -> str:
    return "protocol-mismatch" if benchmark in OUR_SUITE else "published-only"


def build_rows() -> list[dict]:
    rows = []
    for model, benchmark, metric, score, protocol, source_card, notes in ROWS:
        meta = MODELS[model]
        rows.append(
            {
                "model": model,
                "repo": meta["repo"],
                "params": meta["params"],
                "family": meta["family"],
                "benchmark": benchmark,
                "metric": metric,
                "score": score,
                "protocol": protocol,
                "source_card": source_card,
                "source_url": meta["url"],
                "comparability": comparability(benchmark),
                "notes": notes,
            }
        )
    return rows


def build_manifest(rows: list[dict]) -> dict:
    return {
        "generated_utc": "2026-12-07T00:00:00Z",
        "scope": (
            "Published benchmark values for the external comparison set. Every row is "
            "traceable to a fetched model card in external/model_cards/. Values are "
            "percentages unless the metric says otherwise. Published numbers are not "
            "protocol-matched to our clean harness."
        ),
        "comparability_legend": {
            "comparable": "Matched-harness rerun; none yet.",
            "protocol-mismatch": "Benchmark is in our clean suite, but the published protocol differs; use as context and rerun before claiming a win.",
            "published-only": "Benchmark is not in our clean suite; cannot be compared to our results without a new run.",
        },
        "ours": OURS,
        "rows": rows,
        "conflicts": CONFLICTS,
        "excluded_unverified": EXCLUDED_UNVERIFIED,
        "models_without_published_numbers": [
            {
                "model": "sarvam-m",
                "reason": "Card reports relative gains (+20% Indic, +21.6% math) but no absolute benchmark table.",
            },
            {
                "model": "indicgemma-2b",
                "reason": "Card has no benchmark table; it is an Alpaca-style LoRA fine-tune.",
            },
        ],
    }


def build_summary(rows: list[dict]) -> dict:
    models: dict[str, dict] = {}
    for model, meta in MODELS.items():
        models[model] = {
            "repo": meta["repo"],
            "params": meta["params"],
            "license": meta["license"],
            "family": meta["family"],
            "source_card": f"external/model_cards/{meta['card']}",
            "source_url": meta["url"],
            "published_numbers": meta.get("published_numbers", True),
            "benchmarks": {},
        }
    for row in rows:
        bucket = models[row["model"]]["benchmarks"].setdefault(row["benchmark"], [])
        bucket.append(
            {
                "score": row["score"],
                "metric": row["metric"],
                "protocol": row["protocol"],
                "source_card": row["source_card"],
                "comparability": row["comparability"],
                "notes": row["notes"],
            }
        )
    return {
        "manifest": "EXTERNAL_BENCHMARKS.json",
        "note": (
            "Curated per-model view generated by build_external.py. A benchmark can "
            "have multiple values when sources disagree; see the manifest conflicts."
        ),
        "ours": OURS,
        "models": models,
    }


def main() -> None:
    rows = build_rows()
    manifest = build_manifest(rows)
    summary = build_summary(rows)
    (HERE / "EXTERNAL_BENCHMARKS.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    (HERE / "benchmarks.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {len(rows)} rows for {len(MODELS)} models")
    print(f"conflicts: {len(CONFLICTS)}")
    print(f"excluded unverified: {len(EXCLUDED_UNVERIFIED)}")


if __name__ == "__main__":
    main()
