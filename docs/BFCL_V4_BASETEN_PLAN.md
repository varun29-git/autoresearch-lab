# BFCL v4 on Baseten — execution plan

Status: **harness built, waiting on Baseten credentials.**
Owner: benchmark/RL workstream. No GPU campaign is authorized by this document.

## Implementation status

| Component | File | State |
|---|---|---|
| Tool-call adapter | `spark_cpt/bfcl_v4_adapter.py` | Done, 8 unit tests pass |
| Full harness | `spark_cpt/bfcl_v4_harness.py` | Done: single-turn, live, multi-turn, web search, memory |
| Baseten backend | `spark_cpt/baseten_backend.py` | Done: sandbox, inference, web search |
| Unit tests | `spark_cpt/test_bfcl_v4.py` | 8 passing |
| Multi-turn evaluator | official `bfcl_eval` | Verified: ground-truth calls score `valid: true` |
| Memory prerequisite chain | `run_memory` | Implemented; needs a live run to validate |

Dependencies: `bfcl-eval==2025.12.17`, `soundfile`, `serpapi`, `baseten`.

Run:

```bash
# local GPUs
python -m spark_cpt.bfcl_v4_harness --backend local \
  --model /data/antidoom_v3_20261208/base_model \
  --out-dir /data/terminus_bench_20261209/bfcl_v4_full

# Baseten endpoint
python -m spark_cpt.bfcl_v4_harness --backend baseten \
  --endpoint "$BASETEN_MODEL_ENDPOINT" --model-name terminus \
  --out-dir /data/terminus_bench_20261209/bfcl_v4_full
```

## 1. Objective

Score the **complete** BFCL v4 suite (non-live, live, multi-turn, web-search,
memory) for the Terminus checkpoint and for the external comparison models,
using Baseten Sandboxes for tool execution and Baseten Hosted Tools for web
search, with the model served either on Baseten Inference or on the local
2× MI300X.

## 2. What we already have

| Piece | State |
|---|---|
| `bfcl-eval==2025.12.17` data package | Installed in the benchmark image |
| Non-live single-turn runner (`spark_cpt/bfcl_v4.py`) | Written, ran 5 of 7 categories |
| AST multi-call scorer (`repaired_opd_score/bfcl_extra.py`) | Working |
| Tool-call parser (`<tool_call>` / `<arg_key>` / `<arg_value>`) | Working |
| Model checkpoint | `/data/antidoom_v3_20261208/base_model` |
| External models | Qwen3.5-2B, Gemma 4 E2B, Dhir 2B/5B, Krutrim-2 12B |

## 3. What Baseten provides (verified Nov 2026)

| Product | Capability |
|---|---|
| **Sandboxes** | microVM-isolated, stateful, suspend/resume ~25 ms, run commands, read/write files, HTTP, MCP clients, persistent volumes |
| **Hosted Tools** | server-side tool execution; web search via Exa, Keenable, Parallel, You.com; code execution and browser use announced |
| **Inference** | dedicated GPU endpoints or hosted model APIs |
| **Blaxel / Carbon** | 4th-gen microVM sandboxes, IPv6, snapshots, forking, OpenShell policy |

Limits: 10 sandboxes per org by default (raise via support).

## 4. BFCL v4 category map

| Block | Categories | Items (approx) | Baseten component |
|---|---|---:|---|
| Non-live single-turn | simple_python, simple_java, simple_javascript, multiple, parallel, parallel_multiple, irrelevance | ~1,240 | Sandbox (code), local AST scorer |
| Live single-turn | live_simple, live_multiple, live_parallel, live_parallel_multiple, live_irrelevance, live_relevance | ~1,000 | Sandbox (code), local AST scorer |
| Multi-turn | multi_turn_base, multi_turn_miss_func, multi_turn_miss_param, multi_turn_long_context | ~800 | Sandbox (stateful tool execution) + official state evaluator |
| Web search | web_search_base, web_search_no_snippet | ~200 | Hosted Tools (Exa/Parallel) |
| Memory | memory_kv | ~100 | Sandbox volume / KV state |

## 5. Architecture

```
BFCL harness (ours)
   │
   ├── model call   → Baseten Inference endpoint  (or local MI300X)
   │
   ├── code tools   → Baseten Sandbox (microVM)
   │                     ├── python / java / javascript runtimes
   │                     ├── file read/write
   │                     └── HTTP calls
   │
   ├── web search   → Baseten Hosted Tools (Exa / Parallel / You.com)
   │
   └── memory       → Baseten Sandbox volume (KV store)
```

The harness owns the ReAct loop, turn management, and scoring. Baseten owns
execution, search, and state.

## 6. Implementation plan

### Phase 0 — credentials and smoke test (0.5 day)

- Receive `BASETEN_API_KEY` and team/org id.
- `pip install baseten`.
- Create one sandbox, run `python3 --version`, read/write a file.
- Confirm Hosted Tools web search returns results.
- Confirm the model endpoint (or local MI300X) responds.

### Phase 1 — tool-call adapter (0.5–1 day)

- Convert our `<tool_call>…</tool_call>` output to OpenAI-style `tool_calls`.
- Handle parallel calls, missing args, and irrelevance (no call).
- Unit-test against the BFCL v4 non-live answers.

### Phase 2 — non-live + live single-turn (0.5 day)

- Add `simple_java`, `simple_javascript`.
- Add all `live_*` categories.
- Run through the sandbox for code categories; score with the AST matcher.
- Expected GPU time: ~25 min.

### Phase 3 — multi-turn (1 day)

- Integrate `bfcl_eval.eval_checker.multi_turn_eval`.
- Instantiate `involved_classes` inside the sandbox.
- Execute model calls against sandbox state.
- Check final state against ground truth.
- Handle follow-up turns and `initial_config`.
- Expected GPU time: ~1–2 h.

### Phase 4 — web search (1 day)

- Wire Baseten Hosted Tools search into the harness.
- Implement `web_search` and `fetch_url` tool schemas.
- Run `web_search_base` and `web_search_no_snippet`.
- Expected GPU time: ~1–2 h plus API latency.

### Phase 5 — memory (0.5 day)

- Provision a sandbox volume as the KV store.
- Implement the memory tool schema.
- Run `memory_kv`.
- Expected GPU time: ~30 min.

### Phase 6 — full run and report (0.5 day)

- Run all categories for Terminus and the external models.
- Produce the comparison table with per-category breakdown.
- Upload results to S3.

## 7. Credentials and access needed

| Item | Purpose |
|---|---|
| `BASETEN_API_KEY` | Sandboxes, Hosted Tools, Inference |
| Baseten team/org id | Sandbox management |
| Hosted Tools search vendor key (Exa/Parallel/You.com) | Web search categories |
| (Optional) Baseten model endpoint | Serve Terminus or external models |
| S3 credentials (already present) | Result upload |

## 8. Time and cost estimate

| Work | Type | Time |
|---|---|---|
| Phases 0–2 | Engineering | ~1.5–2 days |
| Phase 3 (multi-turn) | Engineering | ~1 day |
| Phase 4 (web search) | Engineering | ~1 day |
| Phase 5 (memory) | Engineering | ~0.5 day |
| **Total engineering** | | **~4–4.5 days** |
| GPU time (all categories) | Compute | **~3–5 h** |
| Sandbox compute | Baseten | small, pay-per-use |
| Web search API | Baseten/vendor | per-query cost |

The earlier "1–2 days" covered only the non-agentic part. With Baseten
removing the sandbox and search infrastructure, the remaining work is the
adapter and the official evaluator, roughly **3–4 days** end to end.

## 9. Risks and limits

- **Tool-call format mismatch.** Our model emits `<tool_call>` blocks; the
  official harness expects OpenAI `tool_calls`. The adapter must be exact.
- **Multi-turn state.** The official evaluator is strict about state; small
  schema differences fail whole turns.
- **Sandbox runtimes.** Java and JavaScript need to be present in the sandbox
  image; the default Python image may not include them.
- **Web search variance.** Search results change over time; scores are not
  perfectly reproducible.
- **Sandbox quota.** 10 concurrent sandboxes by default; parallel evaluation
  needs a quota increase.
- **H100 policy.** `AGENTS.md` currently prohibits H100. If Baseten is used,
  pin A10G/A100 unless the prohibition is explicitly lifted.

## 10. Start checklist (when credentials arrive)

1. Export `BASETEN_API_KEY`.
2. Create a sandbox and run the smoke test.
3. Confirm Hosted Tools search.
4. Confirm the model endpoint.
5. Run Phase 1 adapter tests.
6. Run Phase 2 non-live + live.
7. Proceed to Phase 3–5.
8. Upload results and build the table.

## 11. What this does not change

- The local benchmark results already collected are unaffected.
- The external-model comparison on the local cluster continues independently.
- The RL pipeline fix (`eval_gate.py`) is separate and still needs a re-run.
