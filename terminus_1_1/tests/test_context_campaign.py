"""Reviewed long-context and phase-ledger tests."""
from pathlib import Path
import tempfile
import unittest

from terminus_1_1.driver import DriverState, mark_update
from terminus_1_1.repository_data import turn_aligned_prefix
from terminus_1_1.train_rft import build_args


class ContextTests(unittest.TestCase):
    def config(self, context):
        import json
        from terminus_1_1.campaign import file_sha256
        proof = dict(schema="terminus_1_1_context_receipt_v1", campaign_id="campaign",
            context=context, passed=True, world=2, backend="rccl",
            devices=["MI300X 0", "MI300X 1"], peak_reserved_gib=128.,
            prefill_seconds=1., decode_seconds=1., training_step_exact=True,
            resume_exact=True, assistant_masks_exact=True, snapshot_replay_exact=True)
        path = Path(self.tmp.name) / f"context-{context}.json"
        path.write_text(json.dumps(proof))
        return dict(init="init", weights="weights", tokenizer="tokenizer",
                    output="output", context=context, peak_lr=5e-7,
                    campaign_id="campaign",
                    context_qualification_evidence=dict(path=str(path),
                                                         sha256=file_sha256(path)))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_and_reviewed_contexts(self):
        self.assertEqual(build_args(dict(init="i", weights="w", tokenizer="t",
                                        output="o", context=32768, peak_lr=5e-7)).pack_length, 32768)
        for context in (65536, 131072, 262144):
            self.assertEqual(build_args(self.config(context)).pack_length, context)

    def test_long_context_requires_matching_receipt(self):
        config = self.config(65536)
        import json
        evidence = config["context_qualification_evidence"]
        proof = json.loads(Path(evidence["path"]).read_text())
        proof["context"] = 32768
        Path(evidence["path"]).write_text(json.dumps(proof))
        with self.assertRaises(ValueError):
            build_args(config)
        config = self.config(65536)
        evidence = config["context_qualification_evidence"]
        proof = json.loads(Path(evidence["path"]).read_text())
        proof["passed"] = "false"
        Path(evidence["path"]).write_text(json.dumps(proof))
        with self.assertRaises(ValueError):
            build_args(config)

    def test_prefix_supports_reviewed_long_context(self):
        messages = [dict(role="user", length=1),
                    dict(role="assistant", length=33000)]
        def render(rows):
            return dict(ids=[0] * (sum(row["length"] for row in rows) + 2),
                        loss_spans=[[2, 2 + messages[-1]["length"]]])
        row = turn_aligned_prefix(messages, render, context=65536,
                                  min_message_retention=1., min_token_retention=1.)
        self.assertTrue(row["complete"])


class PhaseLedgerTests(unittest.TestCase):
    def test_rft_and_rl_counters_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = DriverState.fresh("campaign", 0.)
            checkpoint = Path(tmp) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            record = dict(id="math/a", ids=[0, 1, 2], loss_spans=[[1, 3]],
                          capability_cell=("math", "en", "low", "a"))
            mark_update(state, [record], checkpoint=str(checkpoint), metrics=dict(tokens=2),
                        now=1., path=Path(tmp) / "state.json", phase="rft")
            mark_update(state, [record], checkpoint=str(checkpoint), metrics=dict(tokens=2),
                        now=2., path=Path(tmp) / "state.json", phase="rl")
            self.assertEqual(state.phase_count("rft"), 1)
            self.assertEqual(state.phase_count("rl"), 1)
            self.assertEqual(state.phase_update, 2)


if __name__ == "__main__":
    unittest.main()
