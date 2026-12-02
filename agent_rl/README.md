# Bilingual customer-service and tool agent

This campaign trains one full-vocabulary Spark 1.7B-class teacher in English,
Hindi, Bengali, Tamil, Telugu, Kannada, Marathi and Gujarati. It is independent
of production pretraining and the running STEM specialist.

`prepare.py` recovers complete conversations from existing English records and
cached Indic packed shards. It checks call schemas, terminal replies, call/result
balance and assistant-only loss spans. Tool-schema families share one split,
including their language variants. Invalid schemas and unverified thinking-tool
traces are rejected. Existing dialogue semantics remain only partially verified;
passing these checks does not prove every source policy or reply correct.

`environment.py` supplies deterministic refunds, telecom/account changes and
support tickets. Verification is positive and account-bound. Missing information,
bad codes, declined consent, policy refusals, escalation and retryable failures
have explicit state. Writes use minor-unit amounts and idempotency IDs. Reward
checks task state and all attempted critical violations, not a reference call
list or text-overlap score. The terminal messaging tool renders an evidence-
checked localized template; this initial RL environment does not grade arbitrary
natural-language replies. Program-authored templates still need independent
native-language fluency qualification.

`train.py` uses full-conversation SFT, then complete-episode RL. Every sampled
assistant decision retains its own exact generation prefix and log probabilities;
user/tool observations never carry a policy-gradient target. Successful episodes
always outrank failed ones; length only separates success. Checked replay supplies
supervised gradients when all sampled outcomes are wrong. Such updates are reported
as replay learning, not claimed as an RL improvement. Initial supervised shares
are 30% state-verified workflow references, 30% customer conversations, 25% tools
and 15% grounded retrieval, measured in expected assistant target tokens. English
receives 40%, Hindi 12%, and each other language 8%. This first workflow phase is
all off-mode; no invented reasoning trace is supervised.

Native acceptance must train, save exact weights and optimizer, then resume in a
new process. Before RL admission the selected SFT model must achieve at least 50%
success on 96 heldout full episodes, with zero observed critical failures and at
least 25% in each language. These are training-admission gates, not product release
or public benchmark claims. Final worlds are excluded from model selection.

`campaign.py` enforces fixed absolute SFT/RL/hard deadlines, monitors progress and
keeps the phases inside one twelve-hour window. A Kubernetes Job can provide a
single bounded retry if its pod is evicted. It never extends the original deadline
on resume. ROCr crash containment and a read-only root are required.
Use AITER's supported `AITER_ROOT_DIR` plus explicit Torch/Triton cache directories
on the project volume; its import otherwise creates a directory under the user
home even when compiled kernels are already cached elsewhere.
Checkpoints share the STEM checkpoint lock, eviction floor and extra headroom. Source,
dependency, tokenizer, template and data hashes belong in the external launch
manifest. Checkpoint pruning happens only after an atomic replacement commits.
Use measured wall-clock checkpoint spacing for fast SFT updates; save at phase
boundaries and operator stops regardless of the interval. An interrupted phase
must checkpoint and return an interruption status without marking itself complete.
A scheduling-only resume fork requires its archived parent manifest, unchanged
data/model/deadlines and an explicit lineage record; ordinary resume stays strict.
The named refund-eligibility observation correction additionally proves identical
assistant gold targets, task worlds and splits, then rebaselines evaluation under
the corrected backend. Expired/refunded orders must report zero refundable amount.
After at least 100 RL updates, a sustained perfect sampled-success streak plus a
clean greedy gate can end this initial environment early; the twelve-hour window
is a ceiling, not a requirement to keep optimizing solved synthetic tasks.

All data, run manifests, results and checkpoints stay outside Git. BFCL/Tau2
scores, general dialogue quality, Indic fluency and production readiness remain
unmeasured unless separately evaluated under their actual protocols.
