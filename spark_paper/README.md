# Terminus 1.5B technical report

`terminus_1_5b_technical_report.tex` is the single authoritative manuscript for the Spark-derived Terminus 1.5B model. `PAPER_COMPLETION.md` records the critique of the older material and the exact work remaining for a final release paper.

The report is deliberately evidence-bounded:

- CPT task results are named by checkpoint, not promoted to final-model results.
- The recorded endpoint is 56.72B scored targets, not a completed 60B schedule.
- Thinking and non-thinking contracts are documented in full; unsupported mode comparisons are not invented.
- SFT observations, auxiliary sibling observations, and CPT observations are kept separate.
- Planned 32K, agentic, quantization, and device claims are excluded until measured.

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

The verifier recomputes the headline BPB/tokenizer statistics and the intermediate task macros from external artifacts and checks them against the values used in the manuscript. It also checks the exact final CPT counter and the reported SFT metrics. It does not contact a VM, start training, or require a GPU.

## Evidence conventions

- **Measured** means an archived evaluation artifact covers the stated denominator.
- **Implemented** means code defines a mechanism; it does not imply an executed campaign.
- **Nominal schedule** means a configured horizon; it is not completed exposure.
- **CPT parent and SFT child** are not compared without a matched protocol.
- **Thinking/non-thinking** are template and loss contracts; low/high effort control is not considered validated without a matched panel.

`manuscript/` and `paper/terminus_systems_paper.tex` describe the separate from-scratch Stack 4 track. They are not inputs to this model's empirical claims.
