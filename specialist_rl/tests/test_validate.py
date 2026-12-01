import copy
import unittest

from specialist_rl.validate import (
    MAX_ERROR_EXAMPLES,
    assert_launch_ready,
    audit_rows,
)


MCQ = "Which choice is correct?\nE. first\nJ. second\nC. third"
START = "<｜start▁of▁sentence｜>"
END = "<｜end▁of▁sentence｜>"
NO_ARGS = {"type": "object", "properties": {}}


def decoded_prompt(user):
    return f"{START}<|System|>Be brief.{END}{START}<|User|>{user}{END}{START}<|Bot|><think>"


def tool(name):
    return {"function": {"name": name, "parameters": NO_ARGS}}


def make_row(item_id, pool, **updates):
    row = {
        "id": item_id,
        "pool": pool,
        "lang": "en",
        "target": "en",
        "source": "unit-test",
        "split": "train",
        "mode": "high",
        "check": "math",
        "gold": "4",
        "prompt": "AAAA",
        "tools": [],
    }
    if pool == "science":
        row.update(check="letter", gold="J")
    elif pool == "translation":
        row.update(lang="hi", target="hi", mode="off", check="chrf", gold="नमस्ते दुनिया")
    elif pool == "instructions":
        row.update(check="reference", gold={
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}],
        })
    elif pool == "knowledge":
        row.update(check="short_answer", gold={"answers": ["an unaligned but present answer"]})
    elif pool in {"tools", "customer"}:
        name = "lookup_order" if pool == "tools" else "escalate_to_human"
        row.update(check="tool_calls", gold=[{"name": name, "arguments": {}}], tools=[tool(name)])
    row.update(updates)
    return row


def valid_rows():
    return [
        make_row("science-1", "science"),
        make_row("math-1", "math"),
        make_row("translation-1", "translation"),
        make_row("if-1", "instructions"),
        make_row("knowledge-1", "knowledge"),
        make_row("tools-1", "tools"),
        make_row("customer-1", "customer"),
    ]


def valid_user_texts():
    return {
        "science-1": MCQ,
        "math-1": "Compute 2 + 2.",
    }


class ValidAuditTests(unittest.TestCase):
    def test_valid_stream_counts_current_gold_lists_and_candidate_readiness(self):
        rows = valid_rows()
        original = copy.deepcopy(rows)
        report = audit_rows((row for row in rows), user_texts=valid_user_texts())

        self.assertEqual(rows, original)
        self.assertEqual(report["rows"], 7)
        self.assertEqual(report["valid_rows"], 7)
        self.assertEqual(report["errors"], {})
        self.assertTrue(report.structural_ready)
        self.assertFalse(report.launch_ready)
        self.assertEqual(report["counts"]["pool"]["science"], 1)
        self.assertEqual(report["counts"]["lang"]["hi"], 1)
        self.assertEqual(report["counts"]["mode"]["off"], 1)
        self.assertEqual(report["counts"]["source"]["unit-test"], 7)
        self.assertEqual(report["counts"]["action_category"], {
            "escalation": 1,
            "lookup": 1,
        })
        with self.assertRaisesRegex(ValueError, "do not authorize training"):
            assert_launch_ready(report)

    def test_decoded_prompt_supplies_science_user_text(self):
        row = make_row("science-decoded", "science")
        report = audit_rows(
            [row],
            decoded_prompts={row["id"]: decoded_prompt(MCQ)},
            require_passrates=True,
        )
        self.assertTrue(report["structural_ready"])
        self.assertFalse(report["launch_ready"])

    def test_matching_off_variant_split_and_source_pass(self):
        base = make_row("math-hi", "math", lang="hi", target="hi")
        off = make_row("math-hi/off", "math", lang="hi", target="hi", mode="off")
        texts = {base["id"]: "दो और दो जोड़ें।", off["id"]: "दो और दो जोड़ें।"}
        report = audit_rows([base, off], user_texts=texts)
        self.assertTrue(report["structural_ready"])


class StructuralFailureTests(unittest.TestCase):
    def assert_error(self, row, fragment, **kwargs):
        report = audit_rows([row], **kwargs)
        self.assertFalse(report["structural_ready"])
        self.assertFalse(report["launch_ready"])
        self.assertTrue(any(fragment in reason for reason in report["errors"]), report["errors"])
        return report

    def test_science_gold_must_be_upper_a_to_j_and_displayed(self):
        row = make_row("science-bad-label", "science", gold="A")
        self.assert_error(row, "teacher_label_not_displayed:A", user_texts={row["id"]: MCQ})
        for gold in ("a", "K", "AA", None):
            with self.subTest(gold=gold):
                row = make_row("science-bad-gold", "science", gold=gold)
                self.assert_error(row, "invalid_science_gold", user_texts={row["id"]: MCQ})

    def test_math_quarantine_is_enforced(self):
        row = make_row("math2-783d9e5557204621", "math")
        self.assert_error(row, "math_known_quarantine")

    def test_translation_target_and_reference_are_enforced(self):
        row = make_row("translation-target", "translation", target="en")
        self.assert_error(row, "translation_target_mismatch")
        row = make_row("translation-reference", "translation", gold="English reference")
        self.assert_error(row, "invalid_translation_reference")

    def test_instruction_following_problem_is_enforced(self):
        row = make_row("if-bad", "instructions", gold={
            "instruction_id_list": [
                "change_case:english_lowercase",
                "change_case:english_capital",
            ],
            "kwargs": [{}, {}],
        })
        self.assert_error(row, "contradictory_case_requirements")

    def test_knowledge_requires_gold_and_supported_language_but_not_alignment(self):
        aligned_free = make_row("knowledge-unaligned", "knowledge", gold={"answers": ["not in a passage"]})
        self.assertTrue(audit_rows([aligned_free])["structural_ready"])
        for gold in (None, {}, {"answers": []}, {"answers": [""]}, {"answers": [3]}):
            with self.subTest(gold=gold):
                self.assert_error(make_row("knowledge-bad", "knowledge", gold=gold), "missing_gold_answers")
        self.assert_error(
            make_row("knowledge-language", "knowledge", lang="th"),
            "unsupported_language:th->en",
        )

    def test_tool_and_customer_repairs_are_enforced(self):
        row = make_row("tools-bad", "tools", tools=[tool("another_tool")])
        self.assert_error(row, "unknown_tool:lookup_order")
        row = make_row(
            "customer-bad",
            "customer",
            gold=[{"name": "escalate_to_human", "arguments": {"unexpected": 1}}],
        )
        self.assert_error(row, "schema:escalate_to_human")

    def test_invalid_rows_unknown_pools_and_duplicate_ids_fail(self):
        self.assert_error(None, "invalid_row")
        self.assert_error(make_row("unknown", "other"), "unsupported_pool:other")
        row = make_row("duplicate", "math")
        report = audit_rows([row, copy.deepcopy(row)], user_texts={"duplicate": "Compute 2 + 2."})
        self.assertEqual(report["errors"], {"duplicate_id": 1})
        self.assertEqual(report["error_examples"]["duplicate_id"][0]["index"], 1)

    def test_off_variants_cannot_cross_splits_or_sources(self):
        base = make_row("math-split", "math")
        off = make_row("math-split/off", "math", mode="off", split="heldout")
        texts = {base["id"]: "Compute 2 + 2.", off["id"]: "Compute 2 + 2."}
        report = audit_rows([base, off], user_texts=texts)
        self.assertEqual(report["errors"], {"off_variant_split_mismatch": 1})

        off = make_row("math-split/off", "math", mode="off", source="different")
        report = audit_rows([base, off], user_texts=texts)
        self.assertEqual(report["errors"], {"off_variant_source_mismatch": 1})

    def test_orphan_variants_and_empty_splits_fail(self):
        orphan = make_row("math-orphan/off", "math", mode="off")
        self.assert_error(orphan, "orphan_off_variant", user_texts={orphan["id"]: "Compute 2 + 2."})
        report = audit_rows([])
        self.assertEqual(report["errors"], {"empty_split": 1})
        self.assertFalse(report["structural_ready"])

    def test_error_examples_are_capped_without_losing_error_counts(self):
        rows = [
            make_row(f"translation-bad-{index}", "translation", gold="English reference")
            for index in range(MAX_ERROR_EXAMPLES + 3)
        ]
        report = audit_rows(rows)
        self.assertEqual(report["errors"]["invalid_translation_reference"], MAX_ERROR_EXAMPLES + 3)
        self.assertEqual(
            len(report["error_examples"]["invalid_translation_reference"]),
            MAX_ERROR_EXAMPLES,
        )


class LaunchGateTests(unittest.TestCase):
    def test_structural_audit_never_authorizes_training_even_with_evidence(self):
        report = audit_rows(
            [make_row("math-launch", "math")],
            user_texts={"math-launch": "Compute 2 + 2."},
            require_passrates=True,
        )
        self.assertTrue(report["structural_ready"])
        self.assertFalse(report["launch_ready"])
        with self.assertRaisesRegex(ValueError, "do not authorize training"):
            assert_launch_ready(report)

        evidence = {"math": {"n": 10, "accuracy": 0.5}}
        self.assertIs(report.set_pass_rates(evidence), report)
        self.assertIs(report["pass_rates"], evidence)
        self.assertFalse(report["launch_ready"])
        with self.assertRaisesRegex(ValueError, "do not authorize training"):
            assert_launch_ready(report)

    def test_only_explicit_prepared_training_manifest_passes(self):
        with self.assertRaisesRegex(ValueError, "do not authorize training"):
            assert_launch_ready({"structural_ready": True, "errors": {}})
        self.assertIsNone(assert_launch_ready({"structural_ready": True, "training_data_ready": True}))

    def test_structural_errors_block_launch_even_with_evidence(self):
        report = audit_rows([make_row("math2-783d9e5557204621", "math")])
        report.set_pass_rates({"math": 1.0})
        self.assertFalse(report["launch_ready"])
        with self.assertRaisesRegex(ValueError, "not structurally ready"):
            assert_launch_ready(report)


if __name__ == "__main__":
    unittest.main()
