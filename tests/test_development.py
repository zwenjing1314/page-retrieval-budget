import unittest

import numpy as np
import torch

from src.evaluate_development import controls, contrast, passes
from src.verify_development import cpu_scores, one_positive


class DevelopmentTests(unittest.TestCase):
    def test_page_offsets(self):
        full = np.array([[10, 6], [4, 4]], dtype=np.float32)
        reduced = np.array([[8, 6], [3, 4]], dtype=np.float32)
        variants = controls(full, reduced, [2, 1], [0, 1, 2])
        self.assertEqual(len(variants), 6)
        np.testing.assert_array_equal(variants["offset"], [.5, -.5])
        np.testing.assert_array_equal(variants["compressed"], [0, 0])
        np.testing.assert_array_equal(variants["zero"], [0, 0])
        for i in range(3):
            np.testing.assert_array_equal(np.sort(variants[f"shuffle_{i}"]), [-.5, .5])

    def test_no_pass_for_ties_or_one_winner(self):
        protocol = dict(seed=0, repetitions=100, quantiles=[.025, .975])
        topics = np.array(["one", "one", "two"])
        def test_stats(results):
            return contrast(np.array(results), np.zeros(3), topics, protocol)
        positive = test_stats([.5, .1, 0])
        self.assertTrue(passes([positive, positive]))
        self.assertFalse(passes([positive, test_stats([0,0,0])]))
        self.assertFalse(passes([test_stats([0,1,0]), positive]))
        self.assertEqual(positive["entered"], 2)

    def test_query_and_page_order_are_independent(self):
        vectors = torch.eye(3).unsqueeze(1)
        queries = [vectors[0], torch.cat((vectors[2], vectors[2]))]
        actual = cpu_scores(vectors, queries, np.array([2, 0, 1]))
        np.testing.assert_array_equal(actual, [[0, 1, 0], [2, 0, 0]])

    def test_single_hit_boundary(self):
        position, metrics = one_positive(list(range(84)), 5)
        self.assertEqual(position, 6)
        self.assertEqual(metrics["nDCG@5"],0.)
        self.assertEqual(metrics["Recall@5"],0.)
        self.assertEqual(metrics["Recall@10"],1.)
        self.assertAlmostEqual(metrics["nDCG@10"],1/np.log2(7))
