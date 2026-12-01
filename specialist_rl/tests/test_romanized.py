import unittest

from specialist_rl.romanized import annotate_row, user_turns


class RomanizedTests(unittest.TestCase):
    def test_only_user_turns_are_checked(self):
        decoded = ("<|System|>English policy<｜end▁of▁sentence｜><|User|>mujhe madad chahiye"
                   "<｜end▁of▁sentence｜><|Bot|>English reasoning<｜end▁of▁sentence｜><|Tool|>result")
        self.assertEqual(user_turns(decoded), "mujhe madad chahiye")
        row = {"lang": "hi", "target": "hi"}
        calls = []
        annotated = annotate_row(row, decoded, lambda text, lang: calls.append((text, lang)) or True)
        self.assertTrue(annotated["romanized_user"])
        self.assertEqual(calls, [("mujhe madad chahiye", "hi")])

    def test_english_target_and_non_romanized_are_unchanged(self):
        english = annotate_row({"lang": "hi", "target": "en"}, "<|User|>anything")
        native = annotate_row({"lang": "hi", "target": "hi"}, "<|User|>मुझे मदद चाहिए", lambda text, lang: False)
        self.assertNotIn("romanized_user", english)
        self.assertNotIn("romanized_user", native)


if __name__ == "__main__":
    unittest.main()
