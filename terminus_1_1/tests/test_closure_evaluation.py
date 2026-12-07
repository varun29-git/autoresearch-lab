import unittest

from terminus_1_1.closure import (admissible_closures, closure_candidates,
                                  closure_frontier, earliest_correct_closure)
from terminus_1_1.evaluation import (capability_certificate, pass_at_k,
                                     per_language_retention, summarize, wilson_interval)
from terminus_1_1.packing import targets_from_ids

from terminus_1_1.tests.support import decision, environment


class ClosureTests(unittest.TestCase):
    def test_closure_preserves_exact_prefix_and_one_forced_token(self):
        class Tokenizer:
            @staticmethod
            def encode(text, add_special_tokens=False):
                class Enc:
                    ids = [1] if text == "</think>" else [2]
                return Enc()

            @staticmethod
            def decode(ids, skip_special_tokens=False):
                return "a\n" if len(ids) == 2 else "a"
        original = decision(environment())
        candidates = closure_candidates(original, Tokenizer(), "</think>", fractions=(.5,))
        candidate = candidates[0]
        self.assertEqual(candidate.action_ids[:-1], original.action_ids[:-1])
        self.assertEqual(candidate.action_ids[-1], 1)
        self.assertEqual(candidate.logp[-1], 0.0)

    def test_frontier_requires_independent_outcomes(self):
        frontier = closure_frontier(True, {.25: [True, True], .5: [True, False], .75: [False, False]})
        self.assertEqual(frontier[0]["accuracy_retention"], 1.0)
        self.assertEqual(frontier[1]["accuracy_retention"], .5)
        self.assertEqual(admissible_closures(frontier, min_accuracy_retention=.75), [.25])

    def test_no_unverified_early_closure(self):
        original = decision(environment())
        original.metadata.update(full_correct=True, closure_outcomes={.25: [False, False], .5: [True, True]})
        class Tokenizer:
            @staticmethod
            def encode(text, add_special_tokens=False):
                class Enc:
                    ids = [1]
                return Enc()

            @staticmethod
            def decode(ids, skip_special_tokens=False):
                return "a\n" if len(ids) == 2 else "a"
        self.assertIsNotNone(earliest_correct_closure(original, Tokenizer(), "</think>"))
        original.metadata["closure_outcomes"] = {.25: [False]}
        self.assertIsNone(earliest_correct_closure(original, Tokenizer(), "</think>"))


class EvaluationTests(unittest.TestCase):
    def test_pass_at_k(self):
        self.assertAlmostEqual(pass_at_k(1, 4, 1), .25)
        self.assertAlmostEqual(pass_at_k(1, 4, 2), .5)
        with self.assertRaises(ValueError):
            pass_at_k(4, 1, 1)

    def test_four_domain_summary(self):
        rows = [dict(domain="math", lang="en", mode="high", family="a", outcome="VERIFIED_PASS",
                     closed=True, fidelity=1., covered=True),
                dict(domain="indic_retention", lang="hi", mode="low", family="b", outcome="MODEL_FAIL",
                     closed=True, fidelity=.9, covered=False),
                dict(domain="repo", lang="en", mode="low", family="c", outcome="INVALID_ENV",
                     closed=False, fidelity=0., covered=False)]
        summary = summarize(rows)
        self.assertEqual(summary[("math", "en", "high")]["accuracy"], 1.)
        self.assertEqual(summary[("indic_retention", "hi", "low")]["accuracy"], 0.)
        self.assertEqual(summary[("repo", "en", "low")]["invalid"], 1)
        retention = per_language_retention(summary, languages=("hi",))
        self.assertFalse(retention["hi"]["evidence_complete"])
        self.assertIsNone(retention["hi"]["retention_passed"])
        self.assertEqual(retention["hi"]["missing_modes"], ["off", "high"])

    def test_capability_does_not_hide_support_loss(self):
        parent = {("math", "en", "high"): dict(status="MEASURED", valid_attempts=1, accuracy=1., closed=1., loop=0., fidelity=1., coverage=1.)}
        candidate = {("math", "en", "high"): dict(status="MEASURED", valid_attempts=1, accuracy=1., closed=1., loop=0., fidelity=1., coverage=1.)}
        with self.assertRaises(ValueError):
            capability_certificate(parent, candidate, paired_evidence=(None, []))
        report = capability_certificate(parent, candidate)
        self.assertFalse(report["new_capability_evidence"])

    def test_wilson(self):
        lo, hi = wilson_interval(50, 100)
        self.assertLess(lo, .5)
        self.assertGreater(hi, .5)

    def test_mask_shift(self):
        ids = [0, 5, 6, 7, 8, 1]
        self.assertEqual(targets_from_ids(ids, [(2, 4)]), [-100, 6, 7, -100, -100])


if __name__ == "__main__":
    unittest.main()
