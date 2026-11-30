# Compact Intelligence — alternate direction

CPU-first engineering for a dense seven-Indic-language + English/STEM/code fallback model with native ternary mobile deployment.

Candidate order is fixed: **A Qwen3-1.7B-Base → B Spark-X2.6-1.7B-Base → C MiniCPM5-2B-Base**. No MoE route is used. The primary from-scratch programme retains priority.

## Evidence status

Completed locally:

- Actual pinned safetensors-header audits for all three candidates, including every tensor's shape, dtype, storage, offsets, tying, and operations.
- Tokenizer smoke audits and conservative reversible vocabulary surgery with tied/untied matrix remapping.
- Direct and activation-aware ternary microexperiments on nine real BF16 checkpoint tensors.
- Exact TQ1_0/TQ2_0 package and BF16 KV-cache arithmetic, including Spark local-window behavior.
- Append-only experiment registry, deterministic dataset manifests, source/license registry, STE-QAT/teacher-loss primitives, and pinned llama.cpp/Android tooling.

Not completed:

- Controlled full Base-model seven-language/English/STEM/code evaluation.
- Full vocabulary-recovery CPT, full-model four-arm ternary quality evaluation, or teacher-guided recovery training.
- Full GGUF conversion, physical Android measurement, first-token latency, energy, sustained thermal behavior, or actual 4 GB fit.

See **[SCORECARD.md](SCORECARD.md)** for the provisional A-first evaluation recommendation and trade-offs, **[CANDIDATE_AUDIT.md](CANDIDATE_AUDIT.md)** for exact architecture inventories, **[ADAPTATION.md](ADAPTATION.md)** for CPT/QAT stages, and **[DEPLOYMENT.md](DEPLOYMENT.md)** for conversion/device execution.

## Current decisive findings

- A has the best combined starting path: official coverage claims for all seven targets, tied embeddings, and a 65K TQ1_0 estimate of **332.86 MB** including tokenizer bytes but excluding GGUF metadata.
- B has the best tokenizer smoke efficiency and lowest KV cache. Its conservative surgery yields **90,511 tokens**, not 65K. Indic Base quality is unproven.
- C's untied head and 2.517B stored parameters put its 65K TQ1_0 estimate at **484.90 MB**, already over the target before GGUF metadata.
- Direct ternary conversion is poor: mean sampled weight errors are approximately **0.594 A**, **0.589 B**, and **0.629 C**. Synthetic calibration gives only small improvements. These are tensor microbenchmarks, not full-model quality results.
- Default llama.cpp ternary mixtures keep embeddings/output at higher precision. Production conversion must use an explicit policy and reject every fallback.

## Boundaries

- Do not use GPU 0 or GPU 1. Do not start/contact cloud GPUs from this tooling. Existing AWS records are not new budget approval.
- Do not modify or monitor the translation worker or `pipeline/`. Translation data is accepted only through read-only, downstream-designated manifests with verified checksums. English thinking text and all schema/special-token boundaries remain exact.
- Keep checkpoints, corpora, GGUFs, imatrix files, generated mappings, and experiment outputs outside Git. Existing `results/` JSON/JSONL/log files are local evidence, not committed trial artifacts.
- Publisher post-trained scores are never substituted for Base results. Tensor microbenchmarks are never called full-model results. Estimates are never called Android measurements.

## Setup and tests

Python 3.11 is recommended. The isolated `.venv` is ignored.

```bash
cd "/Users/varundaiya/CI-1/Alternate direction"
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python -m pytest tests -q
```

The tests also work with stdlib `unittest` for modules that do not require Pytest:

```bash
python3 -m unittest discover -s tests -v
```

Full Base evaluation additionally needs local checkpoint storage and the candidate's compatible Transformers environment. B requires a separately reviewed `transformers==4.57.1` environment and explicit `--allow-custom-code`; C declares 5.6.2. The evaluation entry point is CPU-only and never selects CUDA.

## Reproduce the audits

```bash
# Actual pinned checkpoint metadata/header audit; no full weight download
python3 scripts/audit_candidates.py --online --output results/candidate_architecture.json

# Tokenizer-only audit, A → B → C
python3 scripts/audit_tokenizers.py --output results/tokenizer_audit.json

# Real tensor payloads plus synthetic-activation calibration; not a model-quality run
python3 scripts/real_tensor_ternary.py --output results/real_tensor_ternary.json

# Generic scale/package and exact llama.cpp TQ package arithmetic
python3 scripts/memory_budget.py --output results/memory_budget.json
python3 scripts/gguf_package_budget.py --output results/gguf_package_budget.json
```

The online commands use public Hugging Face metadata and bounded range reads. They do not need or read credentials.

## Base evaluation data contract

`scripts/evaluate_base.py` accepts JSONL records with unique IDs and `task`, `language`, `category`, plus:

- MCQ: `prompt`, nonempty `choices`, and `answer_index`. It scores joint continuation log-probability by default, with optional per-token normalization.
- Perplexity: `text` with at least two tokens.

Languages are `hi`, `bn`, `mr`, `ta`, `te`, `kn`, `gu`, and `en`. Categories should distinguish language, STEM, code, and general reasoning. Evaluation manifests and holdout hashes are mandatory for controlled comparisons.

```bash
python3 scripts/evaluate_base.py --candidate A \
  --dataset /external/evals/base_eval.jsonl \
  --output results/base_A.json --offline --model-path /external/models/Qwen3-1.7B-Base
```

A `--limit` run is explicitly labelled truncated smoke evidence. Full benchmarks should use the complete frozen manifest and confidence intervals.

## Dataset manifests

`data/source_registry.json` records exact source revisions, roles, licenses, and quality risks. It is a review queue, not permission to download everything. `scripts/build_data_manifest.py` inspects JSONL without modifying it, recording exact duplicates, language labels versus scripts, licenses, encoding/NFC/control diagnostics, domain heuristics, lengths, quality rejections, and holdout contamination.

```bash
python3 scripts/build_data_manifest.py --help
```

Indic-GSM8K is evaluation-only in the selected protocol. Sangraha and NVIDIA synthetic translations require component-wise quality review and cross-source deduplication; their advertised token counts are not unique model-token budgets.

## Code map

- `compact/candidates.py`: fixed candidate revisions and architecture registry.
- `compact/checkpoints.py`, `architecture.py`: range I/O and exact tensor inventory.
- `compact/tokenization.py`, `vocab.py`: tokenizer analysis and reversible surgery.
- `compact/ternary.py`, `qat.py`: NumPy PTQ and optional PyTorch STE/teacher losses.
- `compact/memory.py`, `gguf.py`: generic and exact TQ package/KV accounting.
- `compact/evaluation.py`: Base likelihood evaluation.
- `compact/registry.py`, `data_manifest.py`: experiment/data provenance.
- `compact/android.py`: pinned adb benchmark orchestration.
- `scripts/`: reproducible audit, conversion, evaluation, and measurement entry points.
- `tests/`: synthetic numerical, mapping, provenance, format, and command tests.

Historical probes remain under `scripts/probe*.py` and `results/`; they are not the controlled three-candidate Base comparison.
