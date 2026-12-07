"""Driver, named-source and runtime integration tests."""
import json
from pathlib import Path
import tempfile
import unittest

from terminus_1_1 import named_sources
from terminus_1_1.driver import (DriverState, mark_update, run_rft,
                                 run_rollout_phase, select_batch)


def record(domain="math", ident="a", logp=True):
    row = dict(id=domain + "/" + ident, ids=[0, 5, 6, 7, 1],
               loss_spans=[[2, 4]], capability_cell=(domain, "en", "low", ident))
    if logp:
        row["logp"] = [-.1, -.2]
    return row


def all_domains():
    return [record("math"), record("repo"), record("agentic"),
            record("indic_retention"), record("general_replay")]


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "state.json"
        self.checkpoint = Path(self.tmp.name) / "checkpoint.pt"
        self.checkpoint.write_bytes(b"checkpoint")
        self.state = DriverState.fresh("campaign", 0.)
        self.state.save(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_domain_balanced_fresh_selection(self):
        state = DriverState.load(self.path)
        selected = select_batch(all_domains(), state, count=5)
        self.assertEqual({row["capability_cell"][0] for row in selected},
                         {"math", "repo", "agentic", "indic_retention", "general_replay"})
        self.assertEqual(len({row["id"] for row in selected}), 5)

    def test_rft_is_bounded_resumable_and_persisted(self):
        updates = []
        def update(rows, **kwargs):
            updates.append((rows, kwargs))
            return dict(checkpoint=str(self.checkpoint),
                        metrics=dict(tokens=2, ce=1.))
        now = iter([20. * 3600, 21. * 3600, 22. * 3600])
        state = run_rft(all_domains(), state_path=self.path,
            update_fn=update, batch_size=1, max_updates=3, now_fn=lambda: next(now))
        self.assertEqual(state.phase_update, 3)
        self.assertEqual(len(state.consumed_ids), 3)
        self.assertTrue(state.best_checkpoint)
        self.assertEqual(DriverState.load(self.path).phase_update, 3)
        self.assertEqual(len(updates), 3)

    def test_no_duplicate_consumption_after_resume(self):
        state = DriverState.load(self.path)
        state.consumed_ids = ["math/a"]
        state.save(self.path)
        with self.assertRaises(ValueError):
            select_batch([record("math", "a")], state, count=1)

    def test_replay_and_fresh_updates_are_separate(self):
        calls = []
        rows = [record("math", "fresh"), dict(record("math", "replay"), replay=True)]
        def update(batch, **kwargs):
            calls.append(batch)
            return dict(checkpoint=str(self.checkpoint), metrics=dict(tokens=2))
        state = run_rft(rows, state_path=self.path, update_fn=update,
                        batch_size=1, max_updates=2, now_fn=lambda: 20. * 3600)
        self.assertEqual(state.phase_count("rft"), 2)
        self.assertFalse(calls[0][0].get("replay", False))
        self.assertTrue(calls[1][0]["replay"])

    def test_replay_only_rows_are_not_dropped(self):
        rows = [record("math", "fresh"), dict(record("math", "replay"), replay=True)]
        state = run_rft(rows, state_path=self.path,
            update_fn=lambda batch, **kwargs: dict(checkpoint=str(self.checkpoint),
                                                   metrics=dict(tokens=2)),
            batch_size=1, max_updates=2, now_fn=lambda: 20. * 3600)
        self.assertEqual(state.phase_count("rft"), 2)
        self.assertIn("math/replay", state.consumed_ids)
        self.assertEqual(state.consumed_ids.count("math/fresh"), 1)
        self.assertEqual(state.consumed_ids.count("math/replay"), 1)
        state = run_rft(rows, state_path=self.path,
            update_fn=lambda batch, **kwargs: dict(checkpoint=str(self.checkpoint),
                                                   metrics=dict(tokens=2)),
            batch_size=1, max_updates=2, now_fn=lambda: 20. * 3600)
        self.assertEqual(state.phase_count("rft"), 2)

    def test_missing_checkpoint_fails_instead_of_reporting_success(self):
        with self.assertRaises(ValueError):
            mark_update(self.state, [record()], checkpoint="/does/not/exist",
                        metrics=dict(tokens=2), now=10., path=self.path)

    def test_zero_signal_rollout_does_not_step(self):
        calls = []
        def rollout(groups, **kwargs):
            calls.append(kwargs)
            return dict(records=[], reason="all_flat")
        def update(*args, **kwargs):
            raise AssertionError("zero-signal rollout must not update")
        state = run_rollout_phase([], state_path=self.path,
            rollout_fn=rollout, update_fn=update,
            now_fn=lambda: 60. * 3600)
        self.assertEqual(state.phase_update, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state.history[-1]["event"], "zero_signal_rollout")
        self.assertEqual(state.rollout_cursor, 1)

    def test_deadline_cannot_be_passed(self):
        with self.assertRaises(ValueError):
            run_rft(all_domains(), state_path=self.path,
                update_fn=lambda *args, **kwargs: None,
                batch_size=1, max_updates=1, now_fn=lambda: 168. * 3600)


class NamedSourceTests(unittest.TestCase):
    def test_registry_contains_exact_sources(self):
        registry = named_sources.register_sources()
        for name in ("updesh", "swe_rebench", "agentic_v4", "xlam", "aya", "bpcc"):
            self.assertIn(name, registry)

    def test_updesh_and_aya_preserve_language_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            messages = [dict(role="user", content="प्रश्न"),
                        dict(role="assistant", content="उत्तर")]
            path.write_text(json.dumps(dict(id=1, messages=json.dumps(messages))) + "\n")
            row = list(named_sources.updesh_examples(path, subset="math", lang="hi", revision="abcdef123"))
            self.assertEqual(row[0]["lang"], "hi")
            self.assertEqual(row[0]["subset"], "math")
            aya = Path(tmp) / "aya.jsonl"
            aya.write_text(json.dumps(dict(annotation_type="original-annotations",
                language_code="hin", inputs="प्रश्न", targets="उत्तर")) + "\n")
            native = list(named_sources.aya_examples(aya, lang="hi", revision="abcdef123"))
            self.assertEqual(native[0]["provenance"], "human_original_annotation")

    def test_xlam_requires_local_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xlam.jsonl"
            path.write_text(json.dumps(dict(query="Call it", tools="[]",
                answers=json.dumps([dict(name="f", arguments={"x": 1})]))) + "\n")
            row = list(named_sources.tool_examples(path, source_name="xlam", revision="abcdef123"))
            self.assertTrue(row[0]["requires_local_revalidation"])
            self.assertEqual(row[0]["domain"], "agentic")


if __name__ == "__main__":
    unittest.main()
