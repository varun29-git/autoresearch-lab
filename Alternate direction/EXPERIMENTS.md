# Experiment register and reproducibility notes

The authoritative machine-local registry is `results/experiment_registry.jsonl`, written through `compact/registry.py`. IDs are immutable and failed/historical/unrun records are distinct from completed measurements. Raw JSON artifacts and hashes remain outside Git.

## Registered evidence

| Experiment ID | Status | Evidence and limits |
|---|---|---|
| `E0-architecture-checkpoint-audit-v2` | completed | Actual A/B/C configs and all physical safetensors headers plus exact source-file hashes. LFS hashes are official metadata; no full-payload hash or numerical integrity claim. |
| `E0-tokenizer-smoke-audit-v4` | completed | Pinned tokenizers, 25 handcrafted smoke texts, conservative B surgery, complete Qwen declared-token mapping, exact source hashes, and measured wall time. Not a language-quality evaluation. |
| `E0-gguf-package-arithmetic-v3` | completed | Corrected TQ/default-mixture arithmetic: C's untied output head is Q6_K. No GGUF conversion, container bytes, quality, or device measurement. |
| `T0-T1-real-tensor-slices-v1-initial-failure` | failed | Initial real-tensor run failed while aggregating the outlier fraction before producing a report. The error was fixed and the failure log retained. |
| `T0-T1-real-tensor-slices-v2-completed` | completed | Nine actual BF16 tensors with strict completeness and exact source hashes; direct and synthetic-activation calibration. Not full-model quality, QAT, speed, or Android evidence. |

`E0-gguf-package-arithmetic-v1` has an invalid estimated wall-time field and v2 has an incorrect C default output-head type; both are superseded by v3. `E0-tokenizer-smoke-audit-v3` has an invalid estimated wall-time field and is superseded by measured v4. Earlier architecture/tokenizer/real-tensor records are superseded by versions carrying exact dirty-tree source hashes. The immutable registry preserves corrections rather than rewriting history.

## Configured but unrun

`experiments/ternary_arms.json` defines matched T0 direct, T1 calibration, T2 QAT, and T3 QAT+teacher arms. These are `configured_unrun`, not results. CAT-Q's actual learnable-modulation/softened-ternarization/sliding-layer implementation is still required before calling T1 “CAT-Q”; the official release currently says training code will follow separately.

Base-model full evaluation, vocabulary recovery CPT, multilingual CPT/SFT, full QAT, teacher recovery, GGUF conversion, and Android runs remain unrun. They require the appropriate artifacts and separately authorized compute/device access.

## Verification environment

The final isolated environment is recorded in `requirements-cpu.txt`: Python 3.11.15, NumPy 2.4.6, Torch 2.15.0, Transformers 5.6.2, tokenizers 0.23.0rc0, safetensors 0.8.0, huggingface_hub 1.8.0, requests 2.34.2, and pytest 9.2.0. CUDA is unavailable and was not used.

Three dependency-resolution attempts failed before a compatible environment was found: tokenizers 0.23.3 and 0.23.1 violate Transformers 5.6.2's `<=0.23.0` constraint; 0.23.0 has no final release. The successful 0.23.0rc0 environment was used to rerun the tokenizer audit and all tests. Candidate B full-model evaluation still requires a separate reviewed Transformers 4.57.1 environment.

Final Alternate-direction result: **89 tests and 49 subtests passed**. Development failures in the clipped-STE gradient test were resolved by checking the complete dynamic-scale gradient, not by deleting or weakening the test. `pip check`, requirement dry-run resolution, Python compilation, shell syntax, and CLI help checks also passed.
