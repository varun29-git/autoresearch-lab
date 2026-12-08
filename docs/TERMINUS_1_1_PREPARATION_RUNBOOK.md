# Terminus 1.1 preparation runbook

**Status:** operator runbook for the capability-strengthening campaign. It prepares
code, data and evidence; it does not authorize a paid GPU launch. The human
launches and stops every GPU campaign.

**Parent:** the Spark-derived ~1.57B checkpoint (`release-format-20261206`
lineage), 28 layers, width 2048, 65,536 vocabulary, 32K training contract.
This is **not** the 24-layer production Stack 4 recipe.

**Rule:** no stage starts until the previous stage's receipt exists and passes.
A missing receipt is a stop, not a zero.

---

## One-command host run

On the 2×MI300X host, with the repository checked out and the ROCm Python
environment available:

```bash
WORKDIR=/data/terminus11 bash terminus_1_1/run_mi300x.sh
```

This downloads the release checkpoint, converts it to `parent.pt`, stages a
440-record admitted pilot from the rendered S3 rows, prepares the campaign,
runs the CPU preflight, runs the native qualification gate, and performs one
bounded RFT update. It stops on any failed gate. The human still starts the
host and authorizes the paid run.

The individual tools are `terminus_1_1.convert_parent`,
`terminus_1_1.stage_pilot`, `terminus_1_1.campaign`,
`terminus_1_1.prepare_pilot`, `terminus_1_1.qualify_native` and
`terminus_1_1.campaign_runtime`.

If the host does not already have the repository, package the code (no data,
checkpoints, caches or artifacts) and bootstrap:

```bash
# workstation
UPLOAD=1 bash terminus_1_1/package_code.sh

# host
WORKDIR=/data/terminus11 bash terminus_1_1/bootstrap_host.sh
```

For a larger first signal, preserve the domain mix with `SCALE`:

```bash
SCALE=2.5 BATCH_RECORDS=8 MAX_RFT_UPDATES=4 \
  WORKDIR=/data/terminus11 bash terminus_1_1/run_mi300x.sh
```

That stages about 1,100 admitted records and performs four bounded updates.

## 0. Preconditions

The operator must supply, outside Git:

| Input | Meaning |
|---|---|
| `INIT` | local HF directory with `config.json`, `tokenizer.json`, `chat_template.jinja` |
| `WEIGHTS` | the selected parent checkpoint (`.pt`) |
| `TOKENIZER` | exact `tokenizer.json` |
| `TEMPLATE` | exact `chat_template.jinja` |
| `DATA` | external data root for rendered and admitted records |
| `OUT` | external campaign root (configs, receipts, checkpoints) |
| 2×MI300X | exactly two ROCm ranks; H100 is prohibited |

Do not put corpora, checkpoints, receipts or generated configs in Git.

---

## 1. Stabilize the tree

```bash
cd /Users/varundaiya/CI-1
git status --short
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s terminus_1_1/tests -t .
```

Expected: the Terminus 1.1 suite passes. The two known pre-existing failures in
`spark_cpt` (`test_mcq_letter_reward`, an order-dependent OPD validation test)
are outside this package but should be fixed before a campaign handoff.

Commit the active work in small reviewable commits. Do not rewrite published
history.

---

## 2. Render source conversations

Terminus 1.1 consumes **rendered** rows, not raw dataset rows. Use the
production renderer so the model sees exactly the inference template:

```bash
python -m spark_cpt.sft_render \
  /external/data/accepted/*.jsonl \
  --template "$TEMPLATE" \
  --tokenizer "$TOKENIZER" \
  --max-tokens 32768 \
  --out /external/data/rendered/all.jsonl
```

The renderer emits `{id, lang, source, mode, ids, loss_spans, think_tokens,
answer_tokens}`. It drops overlong, forged-boundary, foreign-identity and
wrong-script rows; it never truncates. Keep the drop statistics.

For repository trajectories, the source must be joined to executable task
metadata (F2P/P2P, image, base commit) before rendering. A raw trajectory is
not an admitted task.

---

## 3. Prepare admitted records

Write a manifest outside Git:

```json
{
  "schema": "terminus_1_1_data_manifest_v1",
  "context": 32768,
  "sources": [
    {"name": "deepmath", "path": "/external/data/rendered/deepmath.jsonl",
     "domain": "math", "family": "deepmath", "lang": "en", "mode": "high",
     "limit": 75},
    {"name": "updesh_math_hi", "path": "/external/data/rendered/updesh_math_hi.jsonl",
     "domain": "indic_retention", "family": "updesh/math", "lang": "hi",
     "mode": "low", "limit": 50}
  ],
  "heldout": {"families": ["swe-bench-verified"], "texts": []},
  "quotas": {"math": 75, "repo": 0, "agentic": 0, "indic_retention": 50,
             "general_replay": 0},
  "require_modes": false,
  "require_indic": false
}
```

Then:

```bash
python -m terminus_1_1.prepare_data \
  --manifest /external/data/manifest.json \
  --output /external/data/prepared \
  --context 32768
```

Outputs:

- `records.jsonl` — `{id, ids, loss_spans, capability_cell, source, family, lang, mode, domain}`
- `admission.json` — record counts, cells, source hashes, `contamination: global_overlap_unaudited`
- `manifest.json` — the exact input manifest

The tool fails closed on duplicate IDs, context overflow, missing assistant
spans, held-out family/text overlap, quota mismatch, and (when requested)
missing mode or Indic-language coverage. It does **not** prove semantic
decontamination; that remains an external audit.

For the first pilot, use the 500-example plan in
`docs/TERMINUS_1_1_DATA_PLAN_20261207.md` §6. Do not start with the full 5,800.

---

## 4. Prepare the campaign config

```bash
python -m terminus_1_1.campaign prepare \
  --root "$OUT" \
  --source /Users/varundaiya/CI-1 \
  --repository /Users/varundaiya/CI-1 \
  --init "$INIT" \
  --weights "$WEIGHTS" \
  --tokenizer "$TOKENIZER" \
  --template "$TEMPLATE" \
  --data "$DATA"
```

This writes `$OUT/config.draft.json` and `$OUT/preparation.json`. It does not
launch anything. The draft is non-executable until it has a native receipt and
explicit human authorization.

Optional runtime fields belong inside `config.draft.json["execution"]` before
qualification, for example:

```json
{
  "microbatch": 1,
  "precision": "bf16",
  "activation_checkpointing": false,
  "grad_clip": 1.0,
  "batch_records": 1,
  "max_rft_updates": 1,
  "max_rl_updates": 0,
  "warmup_updates": 10,
  "replay_coefficient": 0.15,
  "checkpoint_reserve_bytes": 0,
  "allowed_domains": ["math", "repo", "agentic", "indic_retention", "general_replay"]
}
```

Editing the draft changes `config_sha256`; `qualify` recomputes it. Do not edit
a qualified config.

---

## 5. Native qualification (2×MI300X)

This is the gate that no CPU test can replace. It runs one bounded update, an
exact checkpoint round trip, a deterministic mask check and a replay check:

```bash
torchrun --standalone --nproc-per-node=2 \
  -m terminus_1_1.qualify_native \
  --config "$OUT/config.draft.json" \
  --records /external/data/prepared/records.jsonl \
  --output "$OUT/qualification"
```

It writes `$OUT/qualification/native-receipt.json` only if every check passes.
The receipt records `world=2`, `backend=rccl`, two MI300X device names,
`peak_reserved_gib`, `seconds`, `resume_exact`, `assistant_masks_exact` and
`snapshot_replay_exact`.

CPU-only preflight before spending GPU time:

```bash
python -m terminus_1_1.qualify_native \
  --config "$OUT/config.draft.json" \
  --records /external/data/prepared/records.jsonl \
  --dry-run
```

Validate a receipt without a GPU:

```bash
python -m terminus_1_1.qualify_native \
  --config "$OUT/config.draft.json" \
  --validate "$OUT/qualification/native-receipt.json"
```

A failed qualification never produces an affirmative receipt. Do not hand-edit
a receipt.

---

## 6. Record human authorization

Only after the native receipt passes:

```bash
python -m terminus_1_1.campaign qualify \
  --config "$OUT/config.draft.json" \
  --native-receipt "$OUT/qualification/native-receipt.json" \
  --human-authorized
```

This writes `$OUT/config.qualified.json`. It still does not launch training.

---

## 7. Bounded pilot

The human launches the paid run. Start with one RFT update, not the full
schedule:

```bash
torchrun --standalone --nproc-per-node=2 \
  -m terminus_1_1.campaign_runtime \
  --config "$OUT/config.qualified.json" \
  --records /external/data/prepared/records.jsonl
```

Check the driver state and events:

```bash
python -m terminus_1_1.campaign status --config "$OUT/config.qualified.json"
```

A successful update must publish a durable checkpoint and an event bound to
`config_sha256`. A zero-target batch must not be checkpointed as success.

---

## 8. Evaluation and selection

Evaluate the parent and the candidate on the same frozen panel:

- math: MATH-500, GSM8K, and a held-out new-family bank;
- repository: clean F2P/P2P, broader regression, false-negative audit;
- agent/tool: schema validity, wrong/unknown tools, recovery, multi-turn success;
- Indic: all seven languages, off/low/high modes, native fidelity;
- English/general: retention and closure.

Use `terminus_1_1.evaluation` for paired manifests and capability certificates.
A positive aggregate does not override a protected cell regression. Missing
evidence is `MISSING`, never zero.

---

## 9. Stop/go rules

1. Do not launch long training until the native receipt passes on the intended
   MI300X pair.
2. Stop SFT scaling when 2K does not beat 1K in execution/support, when
   repository looping rises materially, or when any Indic cell regresses beyond
   tolerance.
3. Discard RL if it does not beat the best RFT at matched wall-clock or if
   pass@k/new-family support shrinks.
4. Stop at 64K if 128K does not fit or if 64K already hurts short performance.
5. Always retain the best earlier checkpoint.
6. Report a shorter model honestly.

---

## 10. What this runbook does not do

- It does not download datasets, call a paid teacher, or launch a VM.
- It does not prove semantic decontamination.
- It does not establish MI300X throughput or model quality.
- It does not authorize H100 use.
- It does not turn a CPU test into a native claim.

The next milestone is a passing native receipt plus a measured 500-example
pilot, not more code.
