import sys
import types
import unittest
from unittest.mock import patch

from specialist_rl.packed import answer_from_ids, extract_science_teacher_answers


START = "<｜start▁of▁sentence｜>"
END = "<｜end▁of▁sentence｜>"


class FakeTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens is not False:
            raise AssertionError("special tokens must be retained for message parsing")
        return "".join(self.pieces[index] for index in ids)


def rendered_answer(answer):
    pieces = [f"{START}<|User|>Which option?{END}{START}", "<|Bot|>", answer, END]
    return FakeTokenizer(pieces), list(range(len(pieces)))


class AnswerFromIdsTests(unittest.TestCase):
    def test_extracts_raw_trained_assistant_answer(self):
        tokenizer, ids = rendered_answer("The reasoning is retained.\nAnswer: E")
        answer = answer_from_ids(tokenizer, ids, [(2, 4)], "science")
        self.assertEqual(answer, "The reasoning is retained.\nAnswer: E")

    def test_strips_think_block_and_terminal_token(self):
        tokenizer, ids = rendered_answer(
            "<think>Private reasoning with Answer: C</think>\nFinal explanation.\nAnswer: J"
        )
        answer = answer_from_ids(tokenizer, ids, [(2, 4)], "science")
        self.assertEqual(answer, "Final explanation.\nAnswer: J")

    def test_returns_none_without_a_trained_turn(self):
        tokenizer, ids = rendered_answer("Answer: E")
        self.assertIsNone(answer_from_ids(tokenizer, ids, [], "science"))
        self.assertIsNone(answer_from_ids(tokenizer, ids, [(2, 4)], "tools"))


class ExtractionTests(unittest.TestCase):
    def test_missing_ids_are_omitted_without_inventing_answers(self):
        selector = types.ModuleType("spark_cpt.rl_select")
        selector.documents = lambda root: iter([
            ("math", 4096, "unused", 0, 0, {"id": "science/wanted"}),
            ("science", 4096, "unused", 0, 0, {"id": "science/other"}),
        ])
        with patch.dict(sys.modules, {"spark_cpt.rl_select": selector}):
            answers = extract_science_teacher_answers(
                "unused-root", "unused-tokenizer", {"science/wanted", "science/missing"}
            )
        self.assertEqual(answers, {})

    def test_duplicate_source_ids_are_rejected(self):
        selector = types.ModuleType("spark_cpt.rl_select")
        document = ("science", 4096, "part.segments.jsonl", 0, 0, {"id": "science/duplicate"})
        selector.documents = lambda root: iter([document, document])
        with patch.dict(sys.modules, {"spark_cpt.rl_select": selector}):
            with self.assertRaisesRegex(ValueError, "duplicate science item ID: science/duplicate"):
                extract_science_teacher_answers("unused-root", "unused-tokenizer", {"science/duplicate"})


if __name__ == "__main__":
    unittest.main()
