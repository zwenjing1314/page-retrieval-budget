import unittest
from math import log2

import numpy as np

from src.audit_external import evaluate_ranks, verify_contrast
from src.evaluation.graded import graded_metrics
from src.evaluation.ranking import paired


class ExternalAuditTests(unittest.TestCase):
    def test_missing_from_prefix(self):
        metrics, pos = evaluate_ranks(list(range(100)), {100:1, 101:2})
        self.assertIsNone(pos)
        self.assertEqual(sum(metrics.values()), 0.)

    def test_linear_gain(self):
        metrics, pos = evaluate_ranks(list(range(100)), {1:1, 2:2, 110:2})
        self.assertEqual(pos, 2)
        self.assertAlmostEqual(metrics["nDCG@5"], (1/log2(3)+1)/(2+2/log2(3)+.5))
        self.assertEqual(metrics["Recall@100"], 2/3)

    def test_random_prefixes_match(self):
        rng = np.random.default_rng(8)
        for _ in range(50):
            order = rng.permutation(250)[:100].tolist()
            grades = {int(i):int(rng.integers(1,3)) for i in rng.permutation(250)[:int(rng.integers(1,51))]}
            scores,_ = evaluate_ranks(order,grades)
            for m,v in graded_metrics(order,grades).items():
                self.assertAlmostEqual(v,scores[m])

    def test_malformed(self):
        for pages, grades in (([0]*100,{1:1}),(list(range(100)),{3:3}),(list(range(100)),{})):
            with self.assertRaises(ValueError):
                evaluate_ranks(pages,grades)

    def test_interval(self):
        cfg = dict(seed=0, repetitions=200, quantiles=[.025,.975])
        delta = np.array([.1,-.2,.0,.2,.4,-.6,.0])
        stats = paired(delta,np.zeros(len(delta)),cfg)
        verify_contrast(delta,stats,cfg)
        with self.assertRaises(AssertionError):
            verify_contrast(delta,dict(stats,mean=1.),cfg)
