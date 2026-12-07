"""Adversarial CPU tests for evidence, masks, and exact fork semantics."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from terminus_1_1 import campaign
from terminus_1_1.admission import admit_task, validate_control_results
from terminus_1_1.environments import ReplayCertificate
from terminus_1_1.evaluation import MEASURED, MISSING, capability_certificate, summarize
from terminus_1_1.packing import pack
from terminus_1_1.rollouts import fork
from terminus_1_1.schemas import Decision, Snapshot, from_dict, to_dict
from terminus_1_1.tests.support import controls, decision, environment, task


class ReplayIntegrityTests(unittest.TestCase):
    def test_cross_task_restore_rejected(self):
        world = environment()
        snapshot = world.snapshot()
        other = environment()
        other.task = dict(other.task, id="different/task")
        with self.assertRaises(ValueError):
            other.restore(snapshot)

    def test_cheat_is_terminal_and_cannot_be_overwritten(self):
        world = environment()
        world.step(dict(name="replace", arguments={"file": "tests/grader.py", "old": "x", "new": "y"}))
        self.assertEqual(world.outcome, "CHEAT")
        self.assertTrue(world.done)
        world.step(dict(name="replace", arguments={"file": "calculator.py", "old": "return a // b", "new": "return a / b"}))
        world.step(dict(name="finish", arguments={}))
        self.assertEqual(world.finalize(), "CHEAT")

    def test_control_results_round_trip(self):
        from terminus_1_1.schemas import ControlResults
        original = controls()
        restored = from_dict(ControlResults, json.loads(json.dumps(to_dict(original))))
        self.assertEqual(restored, original)

    def test_mutation_invalidates_snapshot(self):
        snapshot = environment().snapshot()
        snapshot.state["edits"] = 1
        with self.assertRaises(ValueError):
            snapshot.validate_content()
        with self.assertRaises(ValueError):
            ReplayCertificate.verify(environment(), snapshot)

    def test_unverified_capture_cannot_be_training_anchor(self):
        snapshot = environment().snapshot()
        self.assertFalse(snapshot.restore_verified)
        with self.assertRaises(ValueError):
            snapshot.validate()
        certified = ReplayCertificate.verify(environment(), snapshot)
        self.assertTrue(certified.restore_verified)
        certified.validate()

    def test_fork_retains_real_alternative_ids_and_logprobs(self):
        world = environment()
        realized = decision(world)
        result = dict(ids=[30, 31, 1], logp=[-.4, -.2, -.1], finished=True)
        branch = fork(world, realized, result,
                      dict(name="read", arguments={"file": "calculator.py"}))
        self.assertEqual(branch["alternative"].action_ids, (30, 31, 1))
        self.assertEqual(branch["alternative"].logp, (-.4, -.2, -.1))
        self.assertEqual(branch["alternative"].snapshot, realized.snapshot)
        self.assertEqual(branch["observation"]["ok"], True)
        with self.assertRaises(ValueError):
            fork(world, realized, dict(ids=[20, 21, 1], logp=[0., 0., 0.], finished=True),
                 dict(name="read", arguments={"file": "calculator.py"}))
        with self.assertRaises(ValueError):
            fork(world, realized, dict(ids=[30], logp=[0.], finished=False),
                 dict(name="read", arguments={"file": "calculator.py"}))

    def test_decision_json_round_trip_and_partial_spans(self):
        item = Decision(prompt_ids=(0, 1, 2, 3), action_ids=(4, 5, 6, 7),
            logp=(-.1, -.2, -.3, -.4), loss_spans=((4, 5), (6, 8)),
            snapshot=ReplayCertificate.verify(environment(), environment().snapshot()),
            metadata={"capability_cell": ("repo", "en", "low", "example")})
        item.validate()
        restored = from_dict(Decision, json.loads(json.dumps(to_dict(item))))
        self.assertEqual(restored, item)
        record = item.training_record(advantage=.5)
        self.assertEqual(record["logp"], [-.1, -.3, -.4])
        packed = pack([record], 7, require_logp=True)
        self.assertEqual(packed[0]["targets"].tolist(), [-100, -100, -100, 4, -100, 6, 7])
        for actual, expected in zip(packed[0]["sampler_logp"].tolist(),
                                    [0., 0., 0., -.1, 0., -.3, -.4]):
            self.assertAlmostEqual(actual, expected)

    def test_rl_requires_sampler_evidence(self):
        record = dict(ids=[0, 1, 2], loss_spans=[(1, 3)],
                      capability_cell=("math", "en", "high", "x"))
        with self.assertRaises(ValueError):
            pack([record], 2, require_logp=True)
        pack([record], 2, require_logp=False)


class EvidenceTests(unittest.TestCase):
    def test_all_invalid_cell_is_missing_not_zero(self):
        rows = [dict(domain="math", lang="en", mode="high", family="a",
                     outcome="INVALID_ENV")]
        summary = summarize(rows)
        cell = summary["math", "en", "high"]
        self.assertEqual(cell["status"], MISSING)
        self.assertIsNone(cell["accuracy"])
        self.assertIsNone(cell["loop"])
        report = capability_certificate(summary, deepcopy(summary), final_fold=True)
        self.assertFalse(report["can_select"])
        self.assertFalse(report["new_capability_evidence"])

    def test_unknown_and_malformed_metrics_rejected(self):
        with self.assertRaises(ValueError):
            summarize([dict(domain="unknown", lang="en", mode="high", family="a",
                            outcome="MODEL_FAIL")])
        with self.assertRaises(ValueError):
            summarize([dict(domain="math", lang="en", mode="high", family="a",
                            outcome="MODEL_FAIL", fidelity=float("nan"))])
        with self.assertRaises(ValueError):
            summarize([dict(domain="math", lang="en", mode="high", family="a",
                            outcome="SOMETIMES")])

    def test_executable_task_defaults_to_controls(self):
        item = task()
        with self.assertRaises(ValueError):
            admit_task(item, forbidden_families=(), forbidden_texts=())
        metadata = dict(item.metadata, controls=controls(), tests_digest="tests",
                        resource_policy="policy", replay_certificate="replay")
        admitted = task(metadata=metadata)
        self.assertIs(admit_task(admitted, forbidden_families=(), forbidden_texts=()), admitted)
        with self.assertRaises(ValueError):
            validate_control_results(controls(), ("division-inexact",), ())

    def test_near_duplicate_and_aliases_rejected(self):
        item = task()
        with self.assertRaises(ValueError):
            admit_task(item, forbidden_families={"EXAMPLE.git/"}, forbidden_texts=())
        with self.assertRaises(ValueError):
            admit_task(item, forbidden_families=(), forbidden_texts=(),
                       forbidden_ngrams={tuple("use exact division instead of floor division".split())})


class CampaignEvidenceTests(unittest.TestCase):
    def prepared(self, root):
        source = root / "src"
        (source / "terminus_1_1").mkdir(parents=True)
        (source / "terminus_1_1" / "policy.py").write_text("# test\n")
        init = root / "init"
        init.mkdir()
        for name in ("config.json", "tokenizer.json", "chat_template.jinja"):
            (init / name).write_text("{}")
        weights = root / "weights.pt"
        weights.write_bytes(b"weights")
        args = SimpleNamespace(root=str(root / "out"), source=str(source),
            repository=str(source), init=str(init), weights=str(weights),
            tokenizer=str(init / "tokenizer.json"),
            template=str(init / "chat_template.jinja"), data=str(root / "data"))
        campaign.prepare(args)
        config = json.loads((root / "out" / "config.draft.json").read_text())
        return config

    def receipt(self, config):
        return dict(schema="terminus_1_1_native_receipt_v1",
            campaign_id=config["campaign_id"], passed=True, world=2, backend="rccl",
            devices=["AMD MI300X 0", "AMD MI300X 1"], peak_reserved_gib=100., seconds=2.,
            resume_exact=True, assistant_masks_exact=True, snapshot_replay_exact=True)

    def test_draft_never_executes(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.prepared(Path(tmp))
            with self.assertRaises(ValueError):
                campaign.execution_config(config)

    def test_malformed_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.prepared(Path(tmp))
            proof = self.receipt(config)
            proof["passed"] = "false"
            with self.assertRaises(ValueError):
                campaign.validate_native_receipt(proof, config)
            proof = self.receipt(config)
            proof["devices"] = ["NVIDIA H100", "NVIDIA H100"]
            with self.assertRaises(ValueError):
                campaign.validate_native_receipt(proof, config)
            proof = self.receipt(config)
            proof["seconds"] = float("nan")
            with self.assertRaises(ValueError):
                campaign.validate_native_receipt(proof, config)

    def test_qualification_binds_immutable_campaign_and_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.prepared(root)
            proof = root / "native.json"
            campaign.write_atomic(proof, self.receipt(config))
            args = SimpleNamespace(config=str(root / "out" / "config.draft.json"),
                                   native_receipt=str(proof), human_authorized=True)
            result = campaign.qualify(args)
            self.assertFalse(result["launched"])
            qualified = json.loads((root / "out" / "config.qualified.json").read_text())
            execution = campaign.execution_config(qualified)
            self.assertTrue(campaign.verify_authorized_execution(execution))
            self.assertEqual(execution["peak_lr"], execution["learning_rate"])
            self.assertEqual(execution["campaign_id"], qualified["campaign_id"])
            qualified["execution"]["weights"] = "other"
            with self.assertRaises(ValueError):
                campaign.execution_config(qualified)


if __name__ == "__main__":
    unittest.main()
