"""Check compression geometry, sampling and exact binary retrieval."""
import unittest

import numpy as np
import torch

from src.compression.pooling import random_prune, sequential_mean, spatial_mean
from src.evaluation.ranking import binary_metrics, by_intent, paired, rank


class PoolingTests(unittest.TestCase):
    def test_group_geometry(self):
        page = torch.eye(16) * torch.arange(1, 17)
        sequential = sequential_mean(page, 2)
        spatial = spatial_mean(page, (4, 4), (2, 4))
        torch.testing.assert_close(sequential, spatial)
        page = torch.eye(32) * torch.arange(1, 33)
        spatial = spatial_mean(page, (4, 8), (2, 4))
        self.assertEqual(spatial[0].nonzero().flatten().tolist(), [0, 1, 2, 3, 8, 9, 10, 11])
        self.assertEqual(spatial[3].nonzero().flatten().tolist(), [20, 21, 22, 23, 28, 29, 30, 31])
        torch.testing.assert_close(spatial.norm(dim=1), torch.ones(4))
        self.assertEqual(sequential_mean(page, 4)[0].nonzero().flatten().tolist(), list(range(8)))

    def test_balanced_remainder_and_bad_inputs(self):
        pooled = sequential_mean(torch.eye(1024), 34)
        self.assertEqual((pooled != 0).sum(1).tolist(), [31]*4 + [30]*30)
        with self.assertRaises(ValueError):
            sequential_mean(torch.tensor([[1.], [-1.]]), 1)
        with self.assertRaises(ValueError):
            spatial_mean(torch.eye(16), (4, 4), (3, 2))

    def test_pruning_keeps_values_and_order(self):
        x = torch.arange(2048).reshape(1024, 2)
        for seed in range(3):
            sampled = random_prune(x, 128, np.random.default_rng(seed))
            self.assertEqual(sampled.shape, (128, 2))
            self.assertTrue((sampled[1:, 0] > sampled[:-1, 0]).all())
            torch.testing.assert_close(sampled, x[sampled[:, 0] // 2])


class RankingTests(unittest.TestCase):
    def test_tie_and_binary(self):
        ids = np.array([9, 2, 5])
        order = rank(ids, np.array([-1., -1., -2.]))
        self.assertEqual(ids[order].tolist(), [2, 9, 5])
        metrics = binary_metrics(ids[order], {9, 5})
        self.assertEqual(metrics["Recall@5"], 1)
        d = 1 / np.log2(3)
        self.assertAlmostEqual(metrics["nDCG@5"], (d + 0.5)/(1 + d))

    def test_paired_units(self):
        rows = {str(i): {"metrics": {"m": v}} for i, v in enumerate((0., 1., 1.))}
        groups = [{"query_ids": {"en": 0, "fr": 1}}, {"query_ids": {"en": 2}}]
        _, mean = by_intent(rows, groups)
        self.assertEqual(mean["m"], 0.75)
        settings = dict(seed=7, repetitions=100, quantiles=[0.025, 0.975])
        self.assertEqual(paired([0.5, 1.], [0.5, 1.], settings)["interval"], [0., 0.])
