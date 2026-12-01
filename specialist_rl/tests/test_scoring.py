import unittest

from specialist_rl.scoring import correctness


class ScoringTests(unittest.TestCase):
    def test_science_accepts_terminal_a_j_answers(self):
        for label in ("A", "E", "G", "I", "J"):
            for answer in (f"</think>Answer: {label}", f"</think>\\boxed{{{label}}}", f"</think>{label}"):
                score, bonus = correctness({"check": "letter", "gold": label, "mode": "high"}, answer)
                self.assertEqual((score, bonus), (1.0, 0.0))

    def test_science_accepts_native_answer_prefixes_and_bold_markdown(self):
        for prefix in ("উত্তর", "उत्तर", "જવાબ", "பதில்", "விடை", "సమాధానం", "ಉತ್ತರ"):
            for template in ("</think>{prefix}: E", "</think>**{prefix}: E**",
                             "</think>**{prefix}:** E", "</think>({prefix}: E)",
                             "</think><{prefix}: E>", "</think>**{prefix}: E**।"):
                answer = template.format(prefix=prefix)
                score, _ = correctness({"check": "letter", "gold": "E", "mode": "high"}, answer)
                self.assertEqual(score, 1.0, answer)

    def test_science_rejects_words_variables_and_multiple_answers(self):
        for answer in ("\\boxed{Distance}", "\\boxed{Cat}", "Answer: E/F", "A because B"):
            score, _ = correctness({"check": "letter", "gold": "A", "mode": "high"}, answer)
            self.assertEqual(score, 0.0)

    def test_thinking_answer_requires_close(self):
        score, _ = correctness({"check": "letter", "gold": "E", "mode": "high"}, "Answer: E")
        self.assertEqual(score, 0.0)

    def test_knowledge_unicode_digits(self):
        row = {"check": "short_answer", "source": "indic_squad", "gold": {"answers": ["१६८३"]}}
        score, _ = correctness(row, "1683")
        self.assertEqual(score, 1.0)

    def test_closed_book_semantics_stay_separate(self):
        row = {"check": "short_answer", "source": "trivia_qa", "gold": {"answers": ["१६८३"]}}
        self.assertEqual(correctness(row, "1682")[0], -0.5)
        self.assertEqual(correctness(row, "I don't know")[0], 0.0)

    def test_fallthrough_uses_the_captured_unpatched_callable(self):
        calls = []
        fallback = lambda item, text: calls.append((item["check"], text)) or (0.75, 0.0)
        row = {"check": "chrf", "gold": "नमस्ते", "mode": "off"}
        self.assertEqual(correctness(row, "नमस्ते", fallback=fallback), (0.75, 0.0))
        self.assertEqual(calls, [("chrf", "नमस्ते")])


if __name__ == "__main__":
    unittest.main()
