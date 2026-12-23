"""Regression tests for query selection and paired capacity analysis."""
import unittest

from src.evaluation.cases import classify, compare_budgets, select_examples, token_influence


class CapacityTests(unittest.TestCase):
    def test_priority_across_boundary(self):
        before, after = [1, 2, 3, 4, 5, 6], [1, 7, 6, 4, 5, 2]
        bad = classify(before, after, {2, 3}, -0.2)
        self.assertEqual(bad[:2], ("harmful", (2, 7)))
        self.assertEqual(bad[2]["harmful_pairs"], 4)
        self.assertEqual(classify(after, before, {2, 3}, 0.2)[:2], ("beneficial", (2, 7)))
        self.assertEqual(classify(before, after, {2, 3}, 0.2)[0], "other")

    def test_stable_requires_same_positive_positions(self):
        before = [1, 2, 3, 4, 5, 6, 7]
        self.assertEqual(classify(before, [1, 2, 3, 4, 6, 5], {1, 4}, 0)[:2], ("stable", (4, 7)))
        self.assertEqual(classify(before, [4, 2, 3, 1, 5, 6], {1, 4}, 0)[0], "other")
        self.assertEqual(classify(before, before, {7}, 0)[0], "other")

    def test_selection_excludes_repeated_intents(self):
        top = dict(top100=[1, 2, 3, 4, 5, 6], metrics={"nDCG@5": 1})
        out = dict(top100=[1, 2, 3, 4, 6, 5], metrics={"nDCG@5": 0})
        groups = dict(zip("12345678", (1, 1, 2, 1, 3, 4, 5, 6)))
        old = {q: out if q in "456" else top for q in groups}
        new = {q: out if q in "123" else top for q in groups}
        lang = {q: "english" if q != "1" else "french" for q in groups}
        positives = {q: {5} for q in groups}
        chosen, _, _ = select_examples(old, new, positives, groups, lang)
        self.assertEqual([i["qid"] for i in chosen], list("235678"))
        groups["6"] = 3
        chosen, _, _ = select_examples(old, new, positives, groups, lang)
        self.assertTrue(chosen[3]["repeated_intent"])

    def test_signed_and_absolute_influence(self):
        values = [-2, 2, -1, 2]
        for kind, expected in [("stable", 0), ("harmful", 0), ("beneficial", 1)]:
            self.assertEqual(token_influence(kind, values, range(4)), expected)
        self.assertEqual(token_influence("harmful", values, [1, 2]), 2)

    def test_capacity_alignment(self):
        data = {k: dict(ward=[k, k], full=[1024, 1024]) for k in (34, 64, 128)}
        data[64]["spatial"] = [0, 1]
        stats = compare_budgets(data, dict(seed=0, repetitions=20, quantiles=[.025, .975]))
        self.assertEqual(len(stats), 3)
        self.assertEqual(stats["ward_34_minus_64"]["interval"], [-30, -30])
