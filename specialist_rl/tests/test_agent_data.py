import copy
import unittest
from collections import Counter

from specialist_rl.agent_data import (
    QuotaError,
    SchemaValidationError,
    action_quotas,
    repair_customer_row,
    repair_tool_row,
    validate_value,
)


NO_ARGS = {"type": "object", "properties": {}}


def tool(name, parameters=NO_ARGS, wrapped=True):
    spec = {"name": name, "parameters": parameters}
    return {"function": spec} if wrapped else spec


def row_for(name="lookup_order", arguments=None, parameters=NO_ARGS, **updates):
    row = {
        "id": "source-1",
        "lang": "en",
        "target": "en",
        "tools": [tool(name, parameters)],
        "gold_calls": [{"name": name, "arguments": arguments or {}}],
        "response": "I can help with that.",
    }
    row.update(updates)
    return row


class SchemaValidationTests(unittest.TestCase):
    def test_recursive_nested_values_and_null(self):
        schema = {
            "type": "object",
            "required": ["profile", "state"],
            "properties": {
                "profile": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "age": {"type": "integer"},
                    },
                },
                "state": {"type": ["string", "null"], "enum": ["open", None]},
            },
        }
        value = {"profile": {"tags": ["a", "b"], "age": 7}, "state": None}
        cleaned = validate_value(value, schema)
        self.assertEqual(cleaned, value)
        self.assertIsNot(cleaned, value)

    def test_boolean_string_conflict_fails_even_with_numeric_policy(self):
        row = row_for(
            arguments={"active": "true"},
            parameters={
                "type": "object",
                "properties": {"active": {"type": "boolean"}},
            },
        )
        cleaned, reason = repair_tool_row(row, numeric_string_policy="json_number")
        self.assertIsNone(cleaned)
        self.assertIn("expected boolean, got string", reason)

    def test_enum_violation_fails(self):
        row = row_for(
            arguments={"state": "closed"},
            parameters={
                "type": "object",
                "properties": {"state": {"type": "string", "enum": ["open"]}},
            },
        )
        cleaned, reason = repair_tool_row(row)
        self.assertIsNone(cleaned)
        self.assertIn("value is not in enum", reason)

    def test_empty_properties_rejects_any_argument(self):
        cleaned, reason = repair_tool_row(row_for(arguments={"unexpected": 1}))
        self.assertIsNone(cleaned)
        self.assertIn("empty properties schema accepts no arguments", reason)
        cleaned, reason = repair_tool_row(row_for(arguments={}))
        self.assertIsNotNone(cleaned)
        self.assertIsNone(reason)

    def test_additional_properties_and_required_are_checked(self):
        schema = {
            "type": "object",
            "properties": {"known": {"type": "number"}},
            "required": ["known"],
            "additionalProperties": False,
        }
        with self.assertRaises(SchemaValidationError):
            validate_value({"known": 1, "extra": 2}, schema)
        with self.assertRaises(SchemaValidationError):
            validate_value({}, schema)

    def test_enum_does_not_confuse_boolean_and_number(self):
        with self.assertRaises(SchemaValidationError):
            validate_value(True, {"enum": [1]})
        self.assertEqual(validate_value(1, {"enum": [1]}), 1)


class ToolRowRepairTests(unittest.TestCase):
    def test_duplicate_offered_tool_names_are_ambiguous(self):
        row = row_for(tools=[tool("lookup_order"), tool("lookup_order", wrapped=False)])
        cleaned, reason = repair_tool_row(row)
        self.assertIsNone(cleaned)
        self.assertEqual(reason, "duplicate_tool:lookup_order")

    def test_unknown_call_is_rejected(self):
        row = row_for(tools=[tool("another_tool")])
        cleaned, reason = repair_tool_row(row)
        self.assertIsNone(cleaned)
        self.assertEqual(reason, "unknown_tool:lookup_order")

    def test_unsupported_thai_target_uses_common_policy(self):
        cleaned, reason = repair_tool_row(row_for(target="th"))
        self.assertIsNone(cleaned)
        self.assertEqual(reason, "unsupported_language:en->th")

    def test_numeric_string_requires_explicit_narrow_policy_and_is_reported(self):
        row = row_for(
            arguments={"count": "42"},
            parameters={
                "type": "object",
                "properties": {"count": {"type": "integer"}},
            },
        )
        cleaned, reason = repair_tool_row(row)
        self.assertIsNone(cleaned)
        self.assertIn("expected integer, got string", reason)

        original = copy.deepcopy(row)
        cleaned, reason = repair_tool_row(row, numeric_string_policy="json_number")
        self.assertIsNone(reason)
        self.assertEqual(cleaned["gold_calls"][0]["arguments"]["count"], 42)
        self.assertEqual(row, original)
        self.assertEqual(cleaned["metadata"]["numeric_string_policy"], "json_number")
        report = cleaned["metadata"]["numeric_string_normalizations"]
        self.assertEqual(report[0]["from"], "42")
        self.assertEqual(report[0]["to"], 42)
        self.assertTrue(report[0]["path"].endswith(".count"))

        row["gold_calls"][0]["arguments"]["count"] = " 42 "
        cleaned, reason = repair_tool_row(row, numeric_string_policy="json_number")
        self.assertIsNone(cleaned)
        self.assertIn("expected integer, got string", reason)

    def test_nested_arguments_are_preserved_and_normalized_only_at_numbers(self):
        row = row_for(
            arguments={
                "filters": {"labels": ["keep", "this"], "limit": "2"},
                "note": "007 is text",
            },
            parameters={
                "type": "object",
                "properties": {
                    "filters": {
                        "type": "object",
                        "properties": {
                            "labels": {"type": "array", "items": {"type": "string"}},
                            "limit": {"type": "integer"},
                        },
                    },
                    "note": {"type": "string"},
                },
            },
        )
        cleaned, reason = repair_tool_row(row, numeric_string_policy="json_number")
        self.assertIsNone(reason)
        arguments = cleaned["gold_calls"][0]["arguments"]
        self.assertEqual(arguments["filters"]["labels"], ["keep", "this"])
        self.assertEqual(arguments["filters"]["limit"], 2)
        self.assertEqual(arguments["note"], "007 is text")

    def test_exact_retry_after_explicit_error_is_rejected(self):
        row = row_for(arguments={})
        previous = {"call": copy.deepcopy(row["gold_calls"][0]), "error": "tool failed"}
        cleaned, reason = repair_tool_row(row, previous_call=previous)
        self.assertIsNone(cleaned)
        self.assertEqual(reason, "contradictory_retry:lookup_order")

        row["tools"][0]["function"]["parameters"] = {
            "type": "object",
            "properties": {"different": {"type": "boolean"}},
        }
        row["gold_calls"][0]["arguments"] = {"different": True}
        cleaned, reason = repair_tool_row(row, previous_call=previous)
        self.assertIsNotNone(cleaned)
        self.assertIsNone(reason)

    def test_valid_free_text_is_preserved(self):
        row = row_for(gold_calls=[], response="  Free-form मदद\nremains unchanged.  ")
        cleaned, reason = repair_tool_row(row)
        self.assertIsNone(reason)
        self.assertEqual(cleaned["response"], row["response"])
        self.assertEqual(cleaned["gold_calls"], [])

    def test_customer_repair_does_not_remove_escalation(self):
        row = row_for(name="escalate_to_human")
        cleaned, reason = repair_customer_row(row)
        self.assertIsNone(reason)
        self.assertEqual(cleaned["gold_calls"][0]["name"], "escalate_to_human")


class ActionQuotaTests(unittest.TestCase):
    quotas = {
        "escalation": 0.25,
        "lookup": 0.25,
        "authentication": 0.15,
        "mutation_or_other": 0.35,
    }

    def training_rows(self):
        names = (
            ["escalate_to_human"] * 5
            + ["lookup_order"] * 5
            + ["authenticate_user"] * 3
            + ["update_order"] * 7
        )
        return [
            row_for(name=name, id=f"train-{index}", split="train")
            for index, name in enumerate(names)
        ]

    def test_customer_quotas_are_deterministic_and_categorized(self):
        rows = self.training_rows()
        original = copy.deepcopy(rows)
        first = action_quotas(rows, self.quotas, seed="fixed-seed")
        second = action_quotas(rows, self.quotas, seed="fixed-seed")
        self.assertEqual(first, second)
        self.assertEqual(rows, original)
        self.assertEqual(len(first), 20)
        self.assertEqual(
            Counter(row["metadata"]["category"] for row in first),
            Counter(
                {
                    "escalation": 5,
                    "lookup": 5,
                    "authentication": 3,
                    "mutation_or_other": 7,
                }
            ),
        )
        self.assertEqual(
            {row["id"] for row in first}, {row["id"] for row in rows}
        )

    def test_insufficient_category_fails_instead_of_renormalizing(self):
        rows = [row_for(id=f"lookup-{index}", split="train") for index in range(4)]
        with self.assertRaisesRegex(
            QuotaError, r"insufficient_category:escalation:required=2,available=0"
        ):
            action_quotas(rows, {"lookup": 0.5, "escalation": 0.5}, seed=3)

    def test_explicit_smaller_target_total_preserves_quotas(self):
        rows = self.training_rows()
        selected = action_quotas(rows, self.quotas, seed="fixed-seed", target_total=10)
        self.assertEqual(len(selected), 10)
        self.assertEqual(Counter(row["metadata"]["category"] for row in selected),
                         Counter({"escalation": 3, "lookup": 2, "authentication": 2, "mutation_or_other": 3}))

    def test_every_valid_heldout_row_is_preserved_without_quota_sampling(self):
        rows = [
            row_for(name="lookup_order", id="train-lookup", split="train"),
            row_for(name="escalate_to_human", id="train-escalation", split="train"),
        ]
        rows.extend(
            row_for(
                name="authenticate_user",
                id=f"heldout-{index}",
                split="heldout",
            )
            for index in range(5)
        )
        rows.append(row_for(id="invalid-heldout", split="heldout", target="th"))
        original_ids = [row["id"] for row in rows]

        selected = action_quotas(rows, {"lookup": 0.5, "escalation": 0.5}, seed=9)
        selected_ids = [row["id"] for row in selected]
        self.assertEqual(len(selected), 7)
        self.assertIn("train-lookup", selected_ids)
        self.assertIn("train-escalation", selected_ids)
        self.assertEqual(
            [row_id for row_id in selected_ids if row_id.startswith("heldout-")],
            [f"heldout-{index}" for index in range(5)],
        )
        self.assertNotIn("invalid-heldout", selected_ids)
        self.assertTrue(
            all(row["metadata"]["category"] for row in selected)
        )
        self.assertEqual(original_ids, [row["id"] for row in rows])


if __name__ == "__main__":
    unittest.main()
