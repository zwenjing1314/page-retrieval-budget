import unittest

import numpy as np
import torch

from src.compression.transport import TransportPool, prior_tokens
from src.evaluation.boundary import boundary, discounted_change, offset


class BoundaryTests(unittest.TestCase):
    def test_enter_exit_and_reorder(self):
        terms = discounted_change([0, 1, 2, 3, 4], [1, 5, 2, 3, 4], {0, 1, 5})
        gain = 1 / np.log2([2, 3, 4])
        self.assertAlmostEqual(terms["entered"], gain[1] / sum(gain))
        self.assertAlmostEqual(terms["exited"], -gain[0] / sum(gain))
        self.assertAlmostEqual(sum(terms.values()), 0.)

    def test_ties_and_swaps(self):
        scores = dict.fromkeys(reversed(range(10)), 0.)
        order = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9]
        after = {i: -float(j) for j, i in enumerate(order)}
        counts = boundary(scores, after, order, {4, 6})
        self.assertEqual([counts[k] for k in ("flips", "eligible", "harmful", "swapped")],
                         [1, 4, 1, 1])
        self.assertEqual(counts["gap_error"], 1.)

    def test_centered_residual(self):
        full = np.array([[4, 2], [1, 1]])
        reduced = np.array([[2, 2], [0, 1]])
        np.testing.assert_array_equal(offset(full, reduced, [2, 1]), [.5, -.5])
        np.testing.assert_array_equal(offset(full, full - 2, [2, 1]), [0., 0.])
        with self.assertRaises(ValueError):
            offset(full, reduced, [0, 1])


class TransportTests(unittest.TestCase):
    def test_balanced_plan_and_uniform_prior(self):
        page = torch.eye(6)
        prior = prior_tokens([page[:3], page[3:]], 6)
        pool = TransportPool(3, prior)
        actual = pool(page)
        torch.testing.assert_close(actual, TransportPool(3, None)(page))
        torch.testing.assert_close(actual.norm(dim=1), torch.ones(3))
        self.assertLess(pool.stats[0]["source_max_abs"], 1e-5)
        with self.assertRaises(ValueError):
            prior_tokens([page[:4], page[4:]], 6)

    def test_empty_fallback(self):
        pool = TransportPool(2, None)
        page = torch.ones(5, 4)
        torch.testing.assert_close(pool(page), torch.full((2, 4), .5))
        self.assertEqual(pool.stats[0]["empty"], 1)
