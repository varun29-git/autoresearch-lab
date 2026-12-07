# Terminus 1.5B: What Trantor forgot

**Gullu, Multi, and Mu: a multilingual model with controllable reasoning**

**Compact Intelligence — December 2026**

The complete, authoritative paper is:

- **PDF:** `spark_paper/terminus_1_5b_technical_report.pdf`
- **LaTeX:** `spark_paper/terminus_1_5b_technical_report.tex`
- **Build and evidence instructions:** `spark_paper/README.md`

This file is only an index, not a second manuscript.

## Paper scope

Terminus 1.5B is a 1.573B-parameter multilingual model derived from Spark-X2.6-1.7B. It supports English, Hindi, Bengali, Tamil, Telugu, Kannada, Marathi, and Gujarati, with unified thinking and non-thinking responses and native tool calls.

The report covers:

- a compact multilingual vocabulary reducing native-script token counts by 24.7–41.9%;
- a row-wise FP8 mixed-precision training framework with online quantization and selective BF16 computation;
- continual pre-training with multilingual adaptation and replay;
- supervised fine-tuning for direct and reasoning responses;
- multilingual and post-training evaluation, including natural completion.

Headline results include 0.3863 native-script bits per byte, 66.23% non-thinking mean accuracy on GSM8K-Indic, 83.02% high-thinking accuracy on GSM8K, and 58.40% on MATH-500.

The internal completion register remains separate from the public report.
