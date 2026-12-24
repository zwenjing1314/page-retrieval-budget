"""Fixtures for the document pilot and an independent replay of saved rank statistics."""
from itertools import combinations, product
from pathlib import Path
import unittest

import numpy as np

from .analyze_pilot_controls import choose, evaluate
from .analyze_pilot_ranks import decompose, summarize, target_ranks
from .audit_pilot_capacity import extra_evidence, rank_limits, score_options, uniform_gain
from .audit_pilot_pixels import close_pairs
from .bound_pilot_slots import peak_bounds
from .build_pilot_collection import select_pages
from .compare_pilot_menu import split_masks
from .prepare_pilot_checks import accepted
from .score_pilot_collection import gain, pair_transition, positions
from .utils.files import digest, load


class Pilot(unittest.TestCase):
    def test_distance_and_rgb_are_separate(self):
        pages = [dict(phash=h, rgb=c) for h, c in [("00", "a"), ("00", "a"), ("3f", "b"), ("ff", "c")]]
        self.assertEqual(list(close_pairs(pages, pages, True)),
                         [(0, 1, 0, True), (0, 2, 6, False), (1, 2, 6, False), (2, 3, 2, False)])

    def test_page_keys(self):
        pages = [dict(doc=d, page=p) for d, p in [("a", 3), ("b", 3), ("a", 12)]]
        self.assertEqual(select_pages(pages, {"one": dict(doc="a", page="12")}), ([0, 2], {"one": 2}))

    def test_evidence_filter(self):
        for role, result in product(["positive", "mined"], ["answerable", "absent", "partial", "uncertain"]):
            self.assertEqual(accepted(dict(recorded_role=role, judgment=result)),
                             (role, result) in {("positive", "answerable"), ("mined", "absent")})

    def test_symmetric_halves(self):
        for n, m in product(range(2, 6), repeat=2):
            def halves(k):
                return {tuple(a) for count in {k//2, (k+1)//2} for a in combinations(range(k), count)}
            actual = [(tuple(np.flatnonzero(a)), tuple(np.flatnonzero(b))) for a, b in split_masks(n, m)]
            self.assertEqual(len(actual), len(set(actual)))
            self.assertEqual(set(actual), set(product(halves(n), halves(m))))

    def test_family_weight_and_noop(self):
        self.assertEqual(choose(np.array([-2., 1.e-8]), 1.e-7), 0)
        self.assertEqual(choose(np.array([1., 1.]), 1.e-7), 1)
        rows, responses = [], {}
        for i, val in enumerate([4., 4., 2., 0., 0.]):
            rows.append(dict(card=i, family=[0, 0, 1, 2, 3][i], recorded_role="positive" if i < 3 else "mined"))
            responses[i] = dict(change=[val], margin=[-1., val-1.])
        report = evaluate(rows, responses, 1.e-7)
        self.assertEqual(report["gap"], 3.)
        self.assertEqual(report["held_flips"], 6)
        self.assertEqual(len(set(report["changed"])), 3)

    def test_rank_by_insertion_with_ties(self):
        rng = np.random.default_rng(124)
        s = rng.integers(-2, 3, (8, 8)).astype(float)
        pos = np.arange(8)
        before = positions(s, pos)
        for j, k in np.ndindex(s.shape):
            changes = np.array([0., 2., -1., 4.])
            ranks = target_ranks(s[j], j, k, changes)
            self.assertEqual(ranks[0], before[j])
            for v, r in zip(changes, ranks):
                edited = s[j].copy()
                edited[k] += v
                self.assertEqual(list(np.argsort(-edited, kind="stable")).index(j)+1, r)
        ranks, own, rest = decompose(s, s + 5., pos)
        np.testing.assert_array_equal(ranks[0], ranks[3])
        np.testing.assert_allclose(own, -rest)

    def test_counterfactuals_are_shared_per_page(self):
        rows = [{"image_ref": "one"}] * 2
        table = np.array([[0., 1., -1.], [0., -1., 1.]])
        value = summarize(table, rows, np.ones(2, bool))
        self.assertEqual((value["per_question"], value["shared"]), (1., 0.))
        observed = pair_transition(np.array([1., 0.]), np.array([-1., 0.]), np.ones(2, bool), 2.e-5)
        self.assertEqual(observed, {"ahead_to_behind": 1, "tie_to_tie": 1})

    def test_exact_limits_and_expected_discount(self):
        rng = np.random.default_rng(180)
        for n, k in [(7, 2), (5, 3)]:
            options = rng.integers(-2, 3, (n, n, k))
            best, worst = rank_limits(options, np.arange(n))
            for p, page_scores in enumerate(options):
                ranks = []
                for actions in product(range(k), repeat=n):
                    scores = page_scores[np.arange(n), actions]
                    ranks.append(list(np.argsort(-scores, kind="stable")).index(p) + 1)
                self.assertEqual((best[p], worst[p]), (min(ranks), max(ranks)))
                self.assertAlmostEqual(uniform_gain(page_scores, p), gain(np.array(ranks)).mean(), places=13)
        self.assertAlmostEqual(extra_evidence(np.array([3., 9., 7.]), 1, 2), 1.)

    def test_replacement_scores_with_tied_maximum(self):
        import torch
        rng = np.random.default_rng(719)
        w = torch.tensor(rng.integers(-2, 3, (7, 5))).double()
        q = torch.tensor(rng.integers(-2, 3, (11, 5))).double()
        w[1] = w[0]
        slots = torch.tensor([0, 1, 3, 3, 5])
        replacements = torch.eye(5, dtype=w.dtype)
        scores = score_options(q, w, slots, replacements)
        for j, slot in enumerate(slots):
            test = w.clone()
            test[slot] = replacements[j]
            torch.testing.assert_close(scores[:, j+1], (q @ test.T).amax(1))

    def test_token_bounds_include_every_joint_choice(self):
        import torch
        rng = np.random.default_rng(23)
        sim = torch.tensor(rng.normal(size=(9, 5)))
        alternatives = torch.tensor(rng.normal(size=(9, 6)))
        slots = torch.tensor([1, 1, 2, 2, 4, 4])
        bounds = peak_bounds(sim, slots, alternatives)
        peaks = []
        for choices in product(range(3), repeat=3):
            cur = sim.clone()
            for j, pick in enumerate(choices):
                if pick:
                    cur[:, slots[2*j]] = alternatives[:, 2*j+pick-1]
            peaks.append(cur.amax(1))
        peaks = torch.stack(peaks)
        torch.testing.assert_close(peaks.amin(0), bounds[:, 0])
        torch.testing.assert_close(peaks[0], bounds[:, 1])
        torch.testing.assert_close(peaks.amax(0), bounds[:, 2])

    @unittest.skipUnless(Path("runs/pilot-ranks/summary.json").exists(), "local evidence required")
    def test_recorded_rank_replay(self):
        folder = Path("runs/pilot-ranks")
        results = load(folder/"summary.json")
        for filename, hash_value in results["hashes"].items():
            self.assertEqual(digest(Path(filename)), hash_value)
        with np.load(folder/"scores.npz") as data:
            for name in results["audit"]:
                order = np.argsort(-data[name], kind="stable")
                ranks = np.argmax(order == data["pos"][:, None], axis=1) + 1
                stats = results["groups"]["all"][name]
                self.assertAlmostEqual(stats["ndcg5"], gain(ranks).mean())
                self.assertEqual(stats["top5"], int(sum(ranks <= 5)))


if __name__ == "__main__":
    unittest.main()
