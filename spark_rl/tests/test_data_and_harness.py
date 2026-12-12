"""Tests for decontamination, S3/local ingest, rich feedback verifiers, and sandbox stress."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from spark_rl.data import (
    build_specialist_datasets,
    extract_bodhan_agentic_items,
    normalize_antidoom_task_row,
    normalize_dolci_rl_row,
    normalize_rlvr_boost_row,
    normalize_teacher_repair_row,
    normalize_ultradata_rl_row,
    normalize_updesh_row,
)
from spark_rl.decontam import Decontaminator
from spark_rl.harness import (
    select_jet_cuts,
    shape_group_rewards,
    stress_test_sandbox,
    verify_completion,
    verify_many,
)
from spark_rl.specialists import SPECIALIST_ORDER, total_planned_hours


class DataAndHarnessTests(unittest.TestCase):
    def test_total_planned_hours_equals_seven_days(self):
        self.assertAlmostEqual(total_planned_hours(), 168.0)
        self.assertEqual(len(SPECIALIST_ORDER), 7)

    def test_decontaminator_exact_and_13gram(self):
        dec = Decontaminator(ngram_size=5)
        dec.add_texts(["Solve the quadratic equation x^2 - 5x + 6 = 0 over real numbers."], source="aime24")
        self.assertTrue(dec.is_contaminated("solve the   quadratic equation x^2 - 5x + 6 = 0 over real numbers."))
        self.assertTrue(dec.is_contaminated("Please help: Solve the quadratic equation x^2 - 5x for me."))
        self.assertFalse(dec.is_contaminated("Compute the integral of sin(x) from 0 to pi."))

    def test_normalizers_and_dataset_builder(self):
        m = normalize_rlvr_boost_row({
            "id": "boost-math/1",
            "pool": "math",
            "check": "math",
            "gold": "42",
            "user": "What is 6 * 7?",
            "mode": "low",
            "source": "Skywork/Skywork-OR1-RL-Data:train",
        })
        self.assertEqual(m["domain"], "math")
        # Legacy MATH-lighteval / MMLU auxiliary are filtered out by default
        self.assertIsNone(normalize_rlvr_boost_row({
            "id": "old/1", "pool": "math", "check": "math", "gold": "1", "user": "x",
            "source": "DigitalLearningGmbH/MATH-lighteval:train",
        }))

        # Verify 2026 HF schema adapters (UltraData-RL-2609, Dolci-Think-RL-7B, Updesh_beta)
        ud_code = normalize_ultradata_rl_row({
            "uuid": "Code_00001",
            "query": "Read x, print x+1.",
            "ground_truth": {"call_type": "std", "fn_name": None, "inputs": ["2\n"], "outputs": ["3\n"]},
        }, config="Code", idx=0)
        self.assertEqual(ud_code["domain"], "code")
        self.assertTrue(verify_completion(ud_code, "done</think>\n```python\nprint(int(input())+1)\n```", finished=True).correct)

        ud_know = normalize_ultradata_rl_row({
            "uuid": "Knowledge_1", "query": "What smallest?", "ground_truth": "0"
        }, config="Knowledge", idx=0)
        self.assertEqual(ud_know["domain"], "science")

        dolci = normalize_dolci_rl_row({
            "prompt": "user: Solve 3x=12", "ground_truth": ["4"], "dataset": ["math"], "passrate": 0.5, "custom_id": "c1"
        }, 0)
        self.assertEqual(dolci["domain"], "math")
        self.assertEqual(dolci["user"], "Solve 3x=12")

        updesh = normalize_updesh_row({
            "id": 7, "messages": [{"role": "user", "content": "2 + 3 कितना?"}, {"role": "assistant", "content": "उत्तर \\boxed{5}"}]
        }, lang="hi", idx=0)
        self.assertEqual(updesh["domain"], "indic_if")
        self.assertEqual(updesh["gold"], "5")

        c = normalize_teacher_repair_row({
            "id": "repair-code/1",
            "check": "code",
            "gold": {"fn_name": "f", "tests": [{"args": [2], "output": 4}]},
            "user": "Write f(x) returning 2*x",
        })
        self.assertEqual(c["domain"], "code")

        b_items = extract_bodhan_agentic_items({
            "id": "b-1",
            "lang": "hi",
            "source": "agentv2tool",
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            "turns": [
                {"role": "user", "content": "Delhi मौसम बताओ"},
                {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Delhi"}'}}]},
                {"role": "assistant", "content": "25C"},
            ],
        })
        self.assertEqual(len(b_items), 1)
        self.assertEqual(b_items[0]["domain"], "tool_calling")
        self.assertEqual(b_items[0]["gold"], [{"name": "get_weather", "arguments": {"city": "Delhi"}}])

        # Ensure gsm8k tasks are always skipped cleanly
        self.assertIsNone(normalize_antidoom_task_row({
            "id": "gsm8k/1", "domain": "math", "source": "openai/gsm8k", "prompt": "x", "check": "math", "gold": "1"
        }))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            excl = root / "excl.jsonl"
            excl.write_text(json.dumps({"prompt": "Contaminated unique prompt xyz 1 2 3 4 5 6 7 8 9 10 11 12 13"}) + "\n")
            tasks = root / "tasks.jsonl"
            tasks.write_text(
                "\n".join([
                    json.dumps({"id": "t1", "domain": "math", "source": "aime", "prompt": "Contaminated unique prompt xyz 1 2 3 4 5 6 7 8 9 10 11 12 13", "check": "math", "gold": "1"}),
                    *[
                        json.dumps({"id": f"m{i}", "domain": "math", "source": "aime", "prompt": f"Find value {i} + {i}.", "check": "math", "gold": str(2 * i)})
                        for i in range(10)
                    ],
                ]) + "\n"
            )
            man = build_specialist_datasets(
                output_dir=root / "out",
                exclude_paths=[excl],
                local_tasks_jsonl=tasks,
                use_s3=False,
                use_hf=False,
                num_customer_worlds=16,
            )
            self.assertGreaterEqual(man["dropped"].get("contaminated", 0), 1)
            self.assertEqual(man["domains"]["math"]["train"] + man["domains"]["math"]["heldout"], 10)
            self.assertEqual(man["domains"]["agentic_harness"]["train"] + man["domains"]["agentic_harness"]["heldout"], 19)
            pooled={json.loads(line)['id'] for line in (root/'out'/'mopd_pool.jsonl').read_text().splitlines()}
            training={json.loads(line)['id'] for path in (root/'out').glob('*/train.jsonl') for line in path.read_text().splitlines()}
            heldout={json.loads(line)['id'] for path in (root/'out').glob('*/heldout.jsonl') for line in path.read_text().splitlines()}
            self.assertEqual(pooled,training)
            self.assertFalse(pooled & heldout)

    def test_verifiers_and_rich_sdpo_feedback(self):
        code_item = {
            "id": "c/1",
            "check": "code",
            "gold": {"fn_name": "sq", "tests": [{"args": [5], "output": 25}]},
            "lang": "en",
            "mode": "off",
        }
        good = verify_completion(code_item, "```python\ndef sq(x):\n    return x * x\n```", finished=True)
        self.assertTrue(good.correct)
        self.assertEqual(good.feedback, "")

        bad = verify_completion(code_item, "```python\ndef sq(x):\n    return x + x\n```", finished=True)
        self.assertFalse(bad.correct)
        self.assertIn("expected 25", bad.feedback)

        tool_item = {
            "id": "t/1",
            "check": "tool_calls",
            "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
            "gold": [{"name": "search", "arguments": {"query": "cats"}}],
            "lang": "en",
            "mode": "off",
        }
        bad_tool = verify_completion(tool_item, "<tool_call>wrong_fn<arg_key>q</arg_key><arg_value>cats</arg_value></tool_call>", finished=True)
        self.assertFalse(bad_tool.correct)
        self.assertIn("unavailable tool", bad_tool.feedback)

        # Length shaping must never put wrong shorter answer above slower correct answer
        rewards = shape_group_rewards([bad, good, good], [10, 50, 200], 1024, length_weight=0.2)
        self.assertGreater(rewards[1], rewards[2])
        self.assertGreater(rewards[2], rewards[0])

    def test_verify_many_dedup_and_sandbox_stress(self):
        stress = stress_test_sandbox(workers=4)
        self.assertTrue(stress["ok"], stress)
        self.assertEqual(stress["mismatches"], 0)
        self.assertGreater(stress["diagnostics_captured"], 0)

        items = [{"id": "c/dup", "check": "code", "gold": {"fn_name": "f", "tests": [{"args": [3], "output": 9}]}, "lang": "en", "mode": "off"}] * 4
        texts = ["```python\ndef f(x): return x * x\n```"] * 4
        out = verify_many(items, texts, [True, True, False, True])
        self.assertEqual([r.correct for r in out], [True, True, False, True])

    def test_jet_cut_selection(self):
        cuts = select_jet_cuts(
            [{"cap": 200, "mode": "high"}],
            [{"ids": [10, 11, 99, 12, 13, 14, 15, 16], "logp": [0.0] * 8, "finished": False}],
            think_close_id=999,
            break_ids={99},
            group=1,
            seed_str="s1",
        )
        self.assertEqual(len(cuts), 1)
        idx, at, budget = cuts[0]
        self.assertEqual(idx, 0)
        self.assertGreaterEqual(at, 1)
        self.assertGreaterEqual(budget, 1)


if __name__ == "__main__":
    unittest.main()
