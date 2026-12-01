import base64
import copy
import struct
import unittest

from specialist_rl import language_data as data


class TranslationRepairTests(unittest.TestCase):
    def row(self, lang="hi", gold="नमस्ते दुनिया", source="bitext"):
        return {
            "id": "translation/1",
            "source": source,
            "lang": lang,
            "target": "en",
            "gold": gold,
            "mode": "low",
            "prompt_tokens": 999,
        }

    def test_repair_uses_gold_language_and_little_endian_uint16(self):
        row = self.row()
        original = copy.deepcopy(row)
        rendered = []

        def render_off(user):
            rendered.append(user)
            return [1, 258, 65535]

        repaired = data.repair_translation(row, "  Source\ntext  ", render_off)
        expected_user = "Translate the following text into Hindi.\n\n  Source\ntext  "
        self.assertEqual(rendered, [expected_user])
        self.assertEqual(repaired["user"], expected_user)
        self.assertEqual(repaired["target"], "hi")
        self.assertEqual(repaired["mode"], "off")
        self.assertEqual(repaired["prompt_tokens"], 3)
        payload = base64.b64decode(repaired["prompt"])
        self.assertEqual(struct.unpack("<3H", payload), (1, 258, 65535))
        self.assertEqual(row, original)

    def test_opposite_directions_have_distinct_dedup_keys(self):
        hindi = data.translation_dedup_key("  The SAME\n source ", self.row(lang="hi"))
        english = data.translation_dedup_key("the same source", self.row(lang="en", gold="same source"))
        self.assertNotEqual(hindi, english)
        self.assertEqual(hindi, ("the same source", "hi"))
        self.assertEqual(
            hindi,
            data.translation_dedup_key("the same source", self.row(lang="hi", gold="दूसरा अनुवाद")),
        )

    def test_missing_renderer_and_unparseable_source_fail(self):
        with self.assertRaises(ValueError):
            data.repair_translation(self.row(), "source", None)
        for source in (None, "", "  \n", {"text": "source"}):
            with self.subTest(source=source), self.assertRaises(ValueError):
                data.repair_translation(self.row(), source, lambda _: [1])
        with self.assertRaises(ValueError):
            data.translation_dedup_key(None, self.row())

    def test_longtrans_is_not_accepted_as_bitext(self):
        with self.assertRaisesRegex(ValueError, "en_longtrans"):
            data.repair_translation(self.row(source="en_longtrans"), "source", lambda _: [1])

    def test_reference_language_is_validated_not_inferred_from_source(self):
        row = self.row(gold="This is an English reference.")
        self.assertFalse(data.translation_reference_ok(row["gold"], "hi"))
        with self.assertRaisesRegex(ValueError, "reference"):
            data.repair_translation(row, "This source is English too", lambda _: [1])
        self.assertTrue(data.translation_reference_ok("This is English.", "en"))

    def test_bad_renderer_output_fails(self):
        for ids in (None, "", [], [-1], [65536], [1.5]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                data.repair_translation(self.row(), "source", lambda _, ids=ids: ids)


def if_row(ids=None, kwargs=None, lang="en", target="en", split="train", row_id="if/1"):
    if ids is None:
        ids = ["punctuation:no_comma"]
    if kwargs is None:
        kwargs = [{} for _ in ids]
    return {
        "id": row_id,
        "lang": lang,
        "target": target,
        "split": split,
        "user": "Write a response without commas.",
        "gold": {"instruction_id_list": ids, "kwargs": kwargs},
    }


class InstructionFollowingTests(unittest.TestCase):
    def assert_problem(self, row, fragment):
        problem = data.if_problem(row)
        self.assertIsNotNone(problem)
        self.assertIn(fragment, problem)

    def test_common_actual_ifevalg_ids_pass(self):
        ids = [
            "detectable_format:number_bullet_lists",
            "length_constraints:number_paragraphs",
            "language:response_language",
        ]
        kwargs = [{"num_bullets": 3}, {"num_paragraphs": 2}, {"language": "en"}]
        self.assertIsNone(data.if_problem(if_row(ids, kwargs)))

    def test_unsupported_language_target_and_instruction_fail_safely(self):
        self.assert_problem(if_row(lang="fr"), "unsupported_language")
        self.assert_problem(if_row(target="fr"), "unsupported_language")
        self.assert_problem(if_row(["not_a_real:constraint"], [{}]), "unsupported_instruction")
        self.assert_problem(if_row(["language:response_language"], [{"language": "fr"}]), "response_language")

    def test_registry_validator_preserves_valid_additional_constraints(self):
        row = if_row(["new:copy_span_idx"], [{}])
        self.assert_problem(row, "unsupported_instruction")
        self.assertIsNone(data.if_problem(row, lambda instruction_id, kwargs: instruction_id == "new:copy_span_idx"))
        self.assertIn("unsupported_instruction", data.if_problem(row, lambda instruction_id, kwargs: False))

    def test_lowercase_and_all_capital_are_contradictory(self):
        row = if_row(
            ["change_case:english_lowercase", "change_case:english_capital"],
            [{}, {}],
        )
        self.assert_problem(row, "contradictory_case")

    def test_two_and_seven_exact_paragraphs_are_contradictory(self):
        row = if_row(
            ["length_constraints:number_paragraphs", "length_constraints:nth_paragraph_first_word"],
            [{"num_paragraphs": 2}, {"num_paragraphs": 7, "first_word": "Answer"}],
        )
        self.assert_problem(row, "conflicting_exact_paragraph_counts")

    def test_client_twice_and_brown_three_times_conflict_with_unique_words(self):
        for keyword, frequency in (("client", 2), ("brown", 3)):
            with self.subTest(keyword=keyword):
                row = if_row(
                    ["count:unique_words", "keywords:frequency"],
                    [{"N": 20}, {"keyword": keyword, "frequency": frequency, "relation": "at least"}],
                )
                self.assert_problem(row, "repeated_keyword_vs_unique_words")
                self.assertIn(keyword, data.if_problem(row))

    def test_keywords_multiple_repetition_also_conflicts_with_unique_words(self):
        row = if_row(
            ["count:unique_words", "count:keywords_multiple"],
            [{"N": 20}, {"keyword1": "client", "N1": 2}],
        )
        self.assert_problem(row, "repeated_keyword_vs_unique_words")

    def test_native_english_case_constraint_requires_english_response(self):
        native = if_row(["change_case:english_lowercase"], [{}], lang="hi", target="hi")
        self.assert_problem(native, "english_only")
        intended = if_row(["change_case:english_lowercase"], [{}], lang="hi", target="en")
        self.assertIsNone(data.if_problem(intended))
        requested = if_row(
            ["change_case:english_capital", "language:response_language"],
            [{}, {"language": "en"}],
            lang="hi",
            target="hi",
        )
        self.assertIsNone(data.if_problem(requested))

    def test_malformed_gold_and_kwargs_return_problems_not_exceptions(self):
        rows = [
            if_row([], []),
            if_row(["punctuation:no_comma"], []),
            if_row(["punctuation:no_comma"], ["bad"]),
            if_row(["length_constraints:number_paragraphs"], [{"num_paragraphs": "two"}]),
            {"lang": "en", "target": "en"},
            None,
        ]
        for row in rows:
            with self.subTest(row=row):
                self.assertIsInstance(data.if_problem(row), str)

    def test_native_merge_requires_real_decontamination_and_preserves_splits(self):
        with self.assertRaises(ValueError):
            data.merge_native_if_rows([], None)

        train = if_row(lang="hi", target="hi", split="train", row_id="train")
        heldout = if_row(lang="bn", target="bn", split="heldout", row_id="heldout")
        contradictory = if_row(
            ["change_case:english_lowercase", "change_case:english_capital"],
            [{}, {}],
            split="train",
            row_id="contradictory",
        )
        contaminated = if_row(lang="ta", target="ta", split="heldout", row_id="banned")
        missing_split = if_row(row_id="missing-split")
        missing_split.pop("split")
        rows = [train, heldout, contradictory, contaminated, missing_split]

        merged = data.merge_native_if_rows(rows, lambda row: row["id"] == "banned")
        self.assertEqual([row["id"] for row in merged["train"]], ["train"])
        self.assertEqual([row["id"] for row in merged["heldout"]], ["heldout"])
        self.assertEqual(merged["train"][0]["split"], "train")
        self.assertEqual(merged["heldout"][0]["split"], "heldout")


class KnowledgeRepairTests(unittest.TestCase):
    def reading_row(self, row_id="indic_squad/hi/example"):
        return {
            "id": row_id,
            "source": "indic_squad",
            "lang": "hi",
            "target": "hi",
            "gold": {"answers": ["पुराना उत्तर"]},
        }

    def trivia_row(self):
        return {
            "id": "trivia_qa/en/example",
            "source": "trivia_qa",
            "lang": "en",
            "target": "en",
            "gold": {"answers": ["1683", "one thousand six hundred eighty-three"]},
        }

    def test_unicode_decimal_digits_match_ascii_in_token_f1(self):
        self.assertEqual(data.normalize("The १६८३."), ["1683"])
        self.assertEqual(data.token_f1("1683", "१६८३"), 1.0)
        self.assertEqual(data.token_f1("उत्तर १६८३ है", "1683"), 0.5)

    def test_reading_keeps_partial_f1_but_triviaqa_does_not(self):
        reading = self.reading_row()
        reading["gold"] = {"answers": ["नई दिल्ली भारत"]}
        trivia = self.trivia_row()
        trivia["gold"] = {"answers": ["नई दिल्ली भारत"]}
        partial = "</think>नई दिल्ली"
        self.assertGreater(data.knowledge_reward(reading, partial), 0.0)
        self.assertLess(data.knowledge_reward(reading, partial), 1.0)
        self.assertEqual(data.knowledge_reward(trivia, partial), data.WRONG)

    def test_closed_book_abstention_and_hedged_guess_semantics(self):
        answers = ["Paris"]
        self.assertEqual(data.closed_book_reward("</think>I don't know.", answers), 0.0)
        self.assertTrue(data.abstained("</think>मुझे नहीं पता।"))
        self.assertFalse(data.abstained("I don't know, maybe Paris"))
        self.assertEqual(data.closed_book_reward("I don't know, maybe Paris", answers), data.WRONG)
        self.assertEqual(data.closed_book_reward("Paris", answers), 1.0)
        self.assertEqual(data.short_answer_reward("Par", answers), 0.0)

    def test_multiline_claims_are_part_of_the_scored_answer(self):
        self.assertLess(data.short_answer_reward("Paris\nLondon is also the answer", ["Paris"]), 1.0)
        self.assertFalse(data.abstained("I don't know\nParis"))
        self.assertEqual(data.closed_book_reward("I don't know\nParis", ["Paris"]), data.WRONG)

    def test_indicsquad_gold_is_replaced_only_by_aligned_passage_answers(self):
        row = self.reading_row()
        passage = "प्रश्न का सही उत्तर नई दिल्ली है।"
        evidence = {row["id"]: {"answers": ["नई दिल्ली"], "passage": passage}}
        repaired = data.repair_knowledge(row, evidence, passage)
        self.assertEqual(repaired["gold"], {"answers": ["नई दिल्ली"]})
        self.assertEqual(row["gold"], {"answers": ["पुराना उत्तर"]})

    def test_missing_alignment_is_an_explicit_drop(self):
        row = self.reading_row()
        passage = "उत्तर नई दिल्ली है।"
        for aligned in (None, {}, {"other/id": ["नई दिल्ली"]}, {row["id"]: []}):
            with self.subTest(aligned=aligned):
                self.assertIsNone(data.repair_knowledge(row, aligned, passage))

    def test_bad_spans_language_and_mismatched_alignment_evidence_drop(self):
        row = self.reading_row()
        passage = "उत्तर नई दिल्ली है।"
        self.assertIsNone(data.repair_knowledge(row, ["मुंबई"], passage))
        self.assertIsNone(data.repair_knowledge(row, ["English only answer"], passage))
        evidence = {row["id"]: {"answers": ["नई दिल्ली"], "passage": "दूसरा passage"}}
        self.assertIsNone(data.repair_knowledge(row, evidence, passage))
        self.assertIsNone(data.repair_knowledge(row, ["नई दिल्ली"], None))

    def test_mixed_alignment_filters_bad_spans(self):
        row = self.reading_row()
        passage = "उत्तर नई दिल्ली है।"
        repaired = data.repair_knowledge(row, ["मुंबई", "नई दिल्ली", "नई दिल्ली"], passage)
        self.assertEqual(repaired["gold"], {"answers": ["नई दिल्ली"]})

    def test_hardcoded_and_supplied_known_bad_ids_are_quarantined(self):
        passage = "సమాధానం హైదరాబాదు."
        bad = self.reading_row("indic_squad/te/56bfd565a10cfb1400551319")
        bad.update(lang="te", target="te")
        self.assertIsNone(data.repair_knowledge(bad, ["హైదరాబాదు"], passage))
        other = self.reading_row("indic_squad/hi/supplied-bad")
        self.assertIsNone(data.repair_knowledge(
            other,
            ["नई दिल्ली"],
            "उत्तर नई दिल्ली है।",
            known_bad_ids={"indic_squad/hi/supplied-bad"},
        ))

    def test_triviaqa_gold_is_preserved_without_alignment_or_passage(self):
        row = self.trivia_row()
        original = copy.deepcopy(row)
        repaired = data.repair_knowledge(row, None, None)
        self.assertEqual(repaired, original)
        self.assertIs(repaired["gold"], row["gold"])
        self.assertEqual(data.closed_book_reward("1683", repaired["gold"]["answers"]), 1.0)
        self.assertEqual(data.closed_book_reward("168", repaired["gold"]["answers"]), data.WRONG)

    def test_non_indicsquad_still_requires_valid_gold(self):
        for gold in (None, {}, {"answers": []}, {"answers": [""]}, {"answers": [3]}):
            with self.subTest(gold=gold):
                row = self.trivia_row()
                row["gold"] = gold
                self.assertIsNone(data.repair_knowledge(row, ["replacement"], None))


if __name__ == "__main__":
    unittest.main()
