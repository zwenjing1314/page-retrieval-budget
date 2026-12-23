import unittest

import numpy as np
import torch

from src.compression.ward_edits import alternatives, best, errors, prepare
from src.diagnose_edits import transitions
from training.src.compression import WardPool


class WardEditTests(unittest.TestCase):
    def test_all_local_edits_equal_brute_force(self):
        rng = torch.Generator().manual_seed(42)
        for k in [2, 5, 9, 20]:
            x = torch.randn(36, 8, generator=rng)
            edits = prepare(x, k)
            self.assertTrue(torch.equal(edits.baseline, WardPool(k)(x).half().float()))
            q = torch.randn(8, 8, generator=rng)
            w = torch.ones(8).double()/8
            target = (x @ q.T).amax(0)
            base, losses = edits.losses(q, w, target)
            for kind, values in losses.items():
                for i, value in enumerate(values):
                    y = edits.materialize(kind, i)
                    self.assertEqual(y.shape, (k, 8))
                    brute = errors((y @ q.T).amax(0), target, w)
                    self.assertAlmostEqual(value, brute.item(), places=5)
                    self.assertEqual(int((y != edits.baseline).any(1).sum()), 3 if kind == "cut" else 1)
                self.assertTrue(torch.equal(edits.materialize(kind, None), edits.baseline))
                self.assertGreaterEqual(base, 0)

    def test_top_ties_and_negative_values(self):
        scores = torch.tensor([[-1., -3.], [-1., -2.]])
        loss = alternatives(scores, [1], torch.tensor([[-2., -5.]]),
                            torch.tensor([-1., -3.]), torch.ones(2))
        self.assertEqual(loss.item(), 0)

    def test_ties_and_no_eligible_edit(self):
        self.assertIsNone(best(.3, np.array([])))
        self.assertIsNone(best(.3, np.array([.3, .3])))
        self.assertEqual(best(.3, np.array([.2, .1, .1])), 1)
        with self.assertRaises(ValueError):
            best(.3, np.array([np.nan]))

    def test_changes_count_both_sides(self):
        def rows(ids):
            return {"q": dict(top100=ids, metrics={"nDCG@5": 0})}
        record, = transitions(rows([1, 2]), rows([2, 3]), rows([1, 4]), {"q": {1, 2, 3, 4}})
        self.assertEqual([record[k] for k in ("recovered", "lost_retained", "lost_gains", "new")],
                         [[1], [2], [3], [4]])
