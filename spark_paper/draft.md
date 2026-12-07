# Terminus 1.5B: Multilingual Adaptation through Vocabulary Transplantation and Continual Pre-training

**Compact Intelligence — Technical Report, December 2026**

The complete, authoritative paper is now:

- **LaTeX:** `spark_paper/terminus_1_5b_technical_report.tex`
- **PDF:** `spark_paper/terminus_1_5b_technical_report.pdf`
- **Audit and completion register:** `spark_paper/PAPER_COMPLETION.md`
- **Build instructions and evidence tools:** `spark_paper/README.md`

This file is no longer a second manuscript. It is the paper index.

## Scope

Terminus 1.5B is a Spark-derived, 1,573,439,488-parameter multilingual model. A 65,536-piece vocabulary combines 44,224 retained Spark pieces with 21,312 new pieces. Retained embedding rows are copied exactly; new rows use constituent-mean initialization and a separate alignment phase. The backbone has 28 layers, 21 local and seven global attention layers, a per-head sigmoid output gate, and a GELU-gated MLP.

The recorded CPT trajectory contains **56,718,691,135 scored targets**, not a completed 60B schedule. The final BPB evaluation reduces mean native-script BPB from **0.5198 to 0.3863** and the English web/code/math mean from **0.4846 to 0.4767**.

The complete archived task panel at **24.75B targets** reports seven-language macro accuracies of **39.7 on MILU**, **38.4 on MMLU-Indic**, **59.6 on ARC-Indic**, **22.8 on MMLU-Pro-Indic**, and **31.6 on BhashaBench**. These are intermediate-CPT results, not final-model results.

The report documents both **thinking** (low/high effort) and **non-thinking** response contracts with shared weights, assistant-only loss, and native tool calls. Available assistant-stage measurements are reported separately. A matched Terminus low/high/off evaluation is still pending and is not fabricated here.

The earlier Peri-LN/value-residual Stack 4 manuscripts under `manuscript/` and `paper/` describe a different research track and are not the current model paper.
