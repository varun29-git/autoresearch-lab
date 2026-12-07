# Terminus 1.5B technical report

`terminus_1_5b_technical_report.tex` is the authoritative manuscript for **Terminus 1.5B: What Trantor forgot**, the Spark-derived multilingual model. The report follows a conventional technical-report structure: architecture and vocabulary, mixed-precision training, continual pre-training, unified post-training, evaluation, and limitations.

The external paper is model-centered, not an internal audit. It includes:

- a 65,536-piece multilingual vocabulary and tokenizer-efficiency results;
- a row-wise FP8 mixed-precision framework with online quantization and selective BF16 computation;
- continual pre-training with multilingual adaptation and replay;
- unified thinking, non-thinking, and native tool-call contracts;
- late multilingual and post-training scores, including natural completion;
- explicit limitations and remaining evaluation requirements.

`PAPER_COMPLETION.md` is an internal companion, not part of the external manuscript. It records remaining release work and should not be used as the public paper.

## Build

From the repository root:

```bash
python3 spark_paper/generate_figures.py \
  --data-root /Users/varundaiya/ci1-external/spark_cpt/paper_data

cd spark_paper
/Library/TeX/texbin/pdflatex -interaction=nonstopmode -halt-on-error \
  terminus_1_5b_technical_report.tex
/Library/TeX/texbin/pdflatex -interaction=nonstopmode -halt-on-error \
  terminus_1_5b_technical_report.tex
```

Any `pdflatex` on `PATH` works. The report uses standard LaTeX packages only; the corporate logo and remote assets are not required.

The figure generator reads archived run events and evaluation summaries **read-only**. Raw corpora, token shards, checkpoints, credentials, and full trial logs remain outside Git. Set `--data-root` to the local external evidence directory. Generated figures contain only aggregate values suitable for publication.

## Evidence checks

```bash
python3 spark_paper/verify_evidence.py \
  --data-root /Users/varundaiya/ci1-external/spark_cpt/paper_data \
  --eval-root /Users/varundaiya/ci1-external/spark_cpt/eval
```

The verifier recomputes the BPB/tokenizer statistics, the late multilingual scores, the post-training high-thinking metrics, natural completion, and code/tool results. It does not contact a VM, start training, or require a GPU.

## Evidence conventions

- **Measured** means an archived evaluation artifact covers the stated denominator.
- **Implemented** means code defines a mechanism; it does not imply an executed campaign.
- **Nominal schedule** means a configured horizon; it is not completed exposure.
- **CPT parent and SFT child** are not compared without a matched protocol.
- **Thinking/non-thinking** are template and loss contracts; low/high effort control is not considered validated without a matched panel.

`manuscript/` and `paper/terminus_systems_paper.tex` describe the separate from-scratch Stack 4 track. They are not inputs to this model's empirical claims.
