import base64
import struct
import unittest

from specialist_rl.stem import (
    MATH_QUARANTINE,
    OffVariantError,
    PromptError,
    add_off_variants,
    extract_user_text,
    make_off_variant,
    math_quarantine_reason,
    repair_science_row,
    repair_stem_rows,
    science_gold,
)


START = "<｜start▁of▁sentence｜>"
END = "<｜end▁of▁sentence｜>"


def prompt(user, bot="<think>"):
    return f"{START}<|System|>Be brief.{END}{START}<|User|>{user}{END}{START}<|Bot|>{bot}"


def mcq(labels=("E", "J", "C", "G")):
    lines = ["Which choice is correct?"]
    lines.extend(f"{label}. value {index}" for index, label in enumerate(labels, 1))
    return "\n".join(lines)


def row(item_id="science-1", pool="science", **updates):
    value = {
        "id": item_id,
        "pool": pool,
        "lang": "en",
        "target": "en",
        "source": "unit-test",
        "split": "train",
        "mode": "high",
        "check": "letter" if pool == "science" else "math",
        "gold": "A" if pool == "science" else "4",
        "cap": 999,
        "prompt_tokens": 2,
        "prompt": "AAAA",
        "metadata": {"keep": True},
    }
    value.update(updates)
    return value


class ScienceGoldTests(unittest.TestCase):
    def test_shuffled_e_j_c_g_labels_are_not_ordinal_remapped(self):
        text = mcq(("E", "J", "C", "G"))
        for answer, expected in (
            ("Reasoning.\nAnswer: E", "E"),
            ("Reasoning.\nAnswer: J", "J"),
            ("Answer: C", "C"),
            ("Therefore \\boxed{G}.", "G"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(science_gold(text, answer), (expected, None))

    def test_terminal_answer_standalone_and_boxed_forms(self):
        text = mcq(("J", "E", "G", "C"))
        for answer in ("E", "E.", "(E)", "$E$", "\\boxed{E}", "So \\boxed{E}."):
            with self.subTest(answer=answer):
                self.assertEqual(science_gold(text, answer), ("E", None))
        self.assertEqual(science_gold(text, "Reasoning.\nAnswer: \\boxed{J}"), ("J", None))

    def test_displayed_option_syntaxes_and_line_start_requirement(self):
        text = "Question\n(J) first\nE: second\nC) third\nG. fourth"
        self.assertEqual(science_gold(text, "Answer: G"), ("G", None))
        inline = "Question with E. first and J. second on one line"
        self.assertEqual(science_gold(inline, "Answer: E")[1], "missing_displayed_options")

    def test_duplicate_labels_and_nonunique_option_text_are_rejected(self):
        duplicate_label = "Question\nE. first\nJ. second\nE. third"
        self.assertEqual(science_gold(duplicate_label, "Answer: E")[1], "duplicate_option_label:E")
        duplicate_text = "Question\nE. Same choice\nJ. other\nC.   same   choice"
        self.assertEqual(
            science_gold(duplicate_text, "Answer: E")[1],
            "duplicate_option_text:E:C",
        )

    def test_multiple_missing_and_non_letter_answers_are_rejected(self):
        text = mcq()
        cases = {
            None: "missing_teacher_answer",
            "": "missing_teacher_answer",
            "No final answer here.": "missing_terminal_answer",
            "Answer: E/G": "multiple_teacher_answers",
            "Answer: E, J": "multiple_teacher_answers",
            "Answer: E and J": "multiple_teacher_answers",
            "Answer: E or J": "multiple_teacher_answers",
            "Answer: EJ": "multiple_teacher_answers",
            "\\boxed{E/J}": "multiple_teacher_answers",
            "Answer: Distance": "invalid_teacher_answer",
            "\\boxed{Cat}": "invalid_teacher_answer",
            "Answer: x = E": "invalid_teacher_answer",
        }
        for answer, reason in cases.items():
            with self.subTest(answer=answer):
                self.assertEqual(science_gold(text, answer), (None, reason))

    def test_reasoning_variables_and_nonterminal_answers_are_never_captured(self):
        text = mcq()
        for answer in (
            "Let E be the event and J be the distance.",
            "Answer: E\nNow check variable J.",
            "The answer is E",
            "Answer: E because J is a variable",
            "\\boxed{E} was an earlier hypothesis",
        ):
            with self.subTest(answer=answer):
                self.assertIsNone(science_gold(text, answer)[0])
        self.assertEqual(
            science_gold(text, "Let J be a variable.\nAnswer: G"),
            ("G", None),
        )

    def test_teacher_label_must_actually_be_displayed(self):
        self.assertEqual(
            science_gold(mcq(("E", "J", "C", "G")), "Answer: I"),
            (None, "teacher_label_not_displayed:I"),
        )


class ScienceRepairTests(unittest.TestCase):
    def test_raw_teacher_repairs_old_a_b_golds_for_e_g_i_f(self):
        for label, old_gold in (("E", "A"), ("G", "B"), ("I", "A"), ("F", "B")):
            with self.subTest(label=label):
                original = row(f"science-{label}", gold=old_gold, user=mcq(("J", label, "C", "A")))
                before = dict(original)
                repaired, reason = repair_science_row(
                    original,
                    {original["id"]: f"Reasoning.\nAnswer: {label}"},
                )
                self.assertIsNone(reason)
                self.assertEqual(repaired["gold"], label)
                self.assertNotEqual(repaired["gold"], old_gold)
                self.assertEqual(original, before)
                for key in original:
                    if key != "gold":
                        self.assertEqual(repaired[key], original[key])

    def test_missing_empty_or_unusable_raw_teacher_evidence_drops(self):
        original = row(user=mcq(), gold="E")
        cases = (
            ({}, "missing_teacher_answer"),
            ({"other-id": "Answer: E"}, "missing_teacher_answer"),
            ({original["id"]: None}, "missing_teacher_answer"),
            ({original["id"]: "   "}, "unusable_teacher_answer"),
            ({original["id"]: 3}, "unusable_teacher_answer"),
            ({original["id"]: "Answer: Cat"}, "invalid_teacher_answer"),
        )
        for teachers, reason in cases:
            with self.subTest(reason=reason, teachers=teachers):
                self.assertEqual(repair_science_row(original, teachers), (None, reason))

    def test_decoded_prompt_is_accepted_but_bad_prompt_is_explicit(self):
        original = row(text=prompt(mcq()))
        repaired, reason = repair_science_row(original, {original["id"]: "Answer: C"})
        self.assertEqual((repaired["gold"], reason), ("C", None))
        broken = row(text=prompt(mcq(), bot="A prior answer"))
        self.assertEqual(
            repair_science_row(broken, {broken["id"]: "Answer: C"}),
            (None, "non_single_turn_prompt"),
        )


class MathQuarantineTests(unittest.TestCase):
    def test_known_ids_include_off_derivatives(self):
        self.assertEqual(len(MATH_QUARANTINE), 3)
        for item_id in sorted(MATH_QUARANTINE):
            for suffix in ("", "/off"):
                with self.subTest(item_id=item_id + suffix):
                    self.assertEqual(
                        math_quarantine_reason(row(item_id + suffix, pool="math")),
                        "math_known_quarantine",
                    )

    def test_enumerated_multipart_prompts_are_quarantined(self):
        prompts = (
            "Compute both parts.\n1. Find the sum.\n2. Find the product.",
            "Answer (a) for the area and (b) for the perimeter.",
            "Part A: Find x.\nPart B: Find y.",
            "Find (i) the minimum and (ii) the maximum.",
        )
        for text in prompts:
            with self.subTest(text=text):
                self.assertEqual(
                    math_quarantine_reason(row(pool="math", user=text)),
                    "math_enumerated_multi_part",
                )

    def test_open_example_prompts_are_quarantined(self):
        for text in (
            "Give an example of a noncommutative ring.",
            "Please provide a counterexample to this claim.",
            "Find an example satisfying these properties.",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    math_quarantine_reason(row(pool="math", user=text)),
                    "math_open_example_prompt",
                )

    def test_single_answer_math_prompt_is_not_semantically_overrejected(self):
        original = row(pool="math", user="Compute 17 + 25. Put the answer in a box.")
        self.assertIsNone(math_quarantine_reason(original))
        missing = row(pool="math")
        self.assertEqual(math_quarantine_reason(missing), "missing_user_text")


class SparkPromptTests(unittest.TestCase):
    def test_extracts_only_the_single_user_turn(self):
        user = "Solve this.\nKeep the original spacing."
        self.assertEqual(extract_user_text(prompt(user)), user)
        self.assertEqual(extract_user_text(prompt(user, bot="")), user)
        self.assertEqual(extract_user_text(prompt(user, bot="</think>")), user)

    def test_non_single_turn_and_unparseable_prompts_fail(self):
        bad_prompts = (
            "plain text without roles",
            prompt("one") + f"{END}{START}<|User|>two{END}",
            prompt("question", bot="an earlier answer"),
            f"{START}<|Bot|>old{END}{START}<|User|>question{END}",
            f"{START}<|User|>{END}{START}<|Bot|><think>",
        )
        for text in bad_prompts:
            with self.subTest(text=text):
                with self.assertRaises(PromptError):
                    extract_user_text(text)


class OffVariantTests(unittest.TestCase):
    def test_math_off_variant_fields_and_little_endian_uint16_encoding(self):
        original = row(
            "math-hi",
            pool="math",
            lang="hi",
            target="hi",
            gold="42",
            split="heldout",
            metadata={"split_owner": "heldout"},
        )
        calls = []

        def render(text):
            calls.append(text)
            return [1, 258, 65535]

        variant = make_off_variant(original, render, user_text="गणित का प्रश्न")
        self.assertEqual(calls, ["गणित का प्रश्न"])
        self.assertEqual(variant["id"], "math-hi/off")
        self.assertEqual(variant["mode"], "off")
        self.assertEqual(variant["cap"], 2048)
        self.assertEqual(variant["prompt_tokens"], 3)
        self.assertEqual(base64.b64decode(variant["prompt"]), b"\x01\x00\x02\x01\xff\xff")
        self.assertEqual(struct.unpack("<3H", base64.b64decode(variant["prompt"])), (1, 258, 65535))
        for key in ("split", "source", "gold", "lang", "target", "metadata"):
            self.assertEqual(variant[key], original[key])
        self.assertEqual(original["id"], "math-hi")
        self.assertEqual(original["mode"], "high")
        self.assertEqual(original["cap"], 999)

    def test_science_cap_and_decoded_spark_prompt(self):
        original = row("science-bn", lang="bn", gold="G", text=prompt(mcq()))
        variant = make_off_variant(original, lambda text: [10, 20])
        self.assertEqual(variant["cap"], 1024)
        self.assertEqual(variant["gold"], "G")
        self.assertEqual(variant["lang"], "bn")
        self.assertEqual(variant["prompt_tokens"], 2)

    def test_only_indic_non_off_rows_gain_variants_and_splits_stay_isolated(self):
        train = row("train-hi", pool="math", lang="hi", split="train", user="train question")
        heldout = row("heldout-hi", pool="math", lang="hi", split="heldout", user="heldout question")
        english = row("train-en", pool="math", lang="en", split="train", user="English")
        already_off = row("train-off", pool="math", lang="hi", split="train", mode="off", user="Off")
        calls = []

        def render(text):
            calls.append(text)
            return [len(calls)]

        train_output = list(add_off_variants([train, english, already_off], render))
        self.assertEqual(
            [item["id"] for item in train_output],
            ["train-hi", "train-hi/off", "train-en", "train-off"],
        )
        self.assertEqual([item["split"] for item in train_output], ["train"] * 4)
        self.assertEqual(calls, ["train question"])

        heldout_output = list(add_off_variants([heldout], render))
        self.assertEqual([item["id"] for item in heldout_output], ["heldout-hi", "heldout-hi/off"])
        self.assertEqual({item["split"] for item in heldout_output}, {"heldout"})
        self.assertEqual(calls, ["train question", "heldout question"])
        self.assertNotIn("heldout-hi/off", {item["id"] for item in train_output})

    def test_off_generation_fails_explicitly_for_missing_or_bad_input(self):
        with self.assertRaisesRegex(OffVariantError, "missing_user_text"):
            make_off_variant(row("math-hi", pool="math", lang="hi"), lambda text: [1])
        bad = row("math-hi", pool="math", lang="hi", text=prompt("one", bot="old answer"))
        with self.assertRaisesRegex(OffVariantError, "non_single_turn_prompt"):
            make_off_variant(bad, lambda text: [1])
        original = row("math-hi", pool="math", lang="hi", user="question")
        for tokens in ([], [-1], [65536], [True], [1.5]):
            with self.subTest(tokens=tokens):
                with self.assertRaises(OffVariantError):
                    make_off_variant(original, lambda text, tokens=tokens: tokens)


class RepairIteratorTests(unittest.TestCase):
    def test_high_level_repairs_drops_variants_and_audit_counts(self):
        science = row("science-ok", lang="hi", target="hi", gold="A", user=mcq())
        missing = row("science-missing", gold="G", user=mcq())
        math = row("math-ok", pool="math", user="Compute 2 + 2.")
        quarantined = row("math2-783d9e5557204621", pool="math")
        iterator = repair_stem_rows(
            [science, missing, math, quarantined],
            {"science-ok": "Answer: G"},
            lambda text: [7, 8],
        )
        events = list(iterator)
        self.assertEqual(
            [(event[0]["id"] if event[0] else None, event[1]) for event in events],
            [
                ("science-ok", None),
                ("science-ok/off", None),
                (None, "missing_teacher_answer"),
                ("math-ok", None),
                (None, "math_known_quarantine"),
            ],
        )
        self.assertEqual(events[0][0]["gold"], "G")
        self.assertEqual(events[1][0]["gold"], "G")
        self.assertEqual(events[1][0]["cap"], 1024)
        self.assertEqual(events[1][0]["split"], "train")
        self.assertEqual(events[3][0]["gold"], "4")
        self.assertEqual(iterator.counts["seen"], 4)
        self.assertEqual(iterator.counts["kept"], 2)
        self.assertEqual(iterator.counts["dropped"], 2)
        self.assertEqual(iterator.counts["off_variants"], 1)
        self.assertEqual(iterator.counts["emitted"], 3)
        self.assertEqual(iterator.counts["dropped:missing_teacher_answer"], 1)
        self.assertEqual(iterator.counts["dropped:math_known_quarantine"], 1)
        self.assertEqual(iterator.counts["kept:science"], 1)
        self.assertEqual(iterator.counts["kept:math"], 1)

    def test_high_level_math_quarantine_and_science_prompt_failures_are_drops(self):
        multipart = row("math-multi", pool="math", user="(a) Find x. (b) Find y.")
        bad_science = row("science-bad", text=prompt(mcq(), bot="old"))
        events = list(repair_stem_rows(
            [multipart, bad_science],
            {"science-bad": "Answer: E"},
        ))
        self.assertEqual(events[0], (None, "math_enumerated_multi_part"))
        self.assertEqual(events[1], (None, "non_single_turn_prompt"))

    def test_caller_supplied_text_maps_are_keyed_by_id(self):
        original = row("science-map", user=None)
        iterator = repair_stem_rows(
            [original],
            {"science-map": "Answer: E"},
            user_texts={"science-map": mcq()},
        )
        [(repaired, reason)] = list(iterator)
        self.assertIsNone(reason)
        self.assertEqual(repaired["gold"], "E")


if __name__ == "__main__":
    unittest.main()
