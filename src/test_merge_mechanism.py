"""Small deterministic checks of the local counterfactual identities."""
import unittest

import numpy as np
import torch

from .analyze_merge_blocks import interaction, loss_terms
from .build_merge_blocks import peaks
from .compression.merge_blocks import searches, materialize
from .probe_representatives import alternatives
from .probe_shared_edits import choices


class TestCounterfactuals(unittest.TestCase):
    def test_oriented_overlap(self):
        for a,b,d,e,c in np.ndindex((3,)*5):
            expected=max(b,d,c)+max(a,e,c)-max(a,d,c)-max(b,e,c)
            self.assertEqual(interaction(a,b,d,e,c),expected)

    def test_two_recoveries_and_gain(self):
        terms=loss_terms(np.array([[.90,.89,.55,.60],[.70,.70,.60,.75]]),
                         np.array([[.86,.84],[.70,.70]]))
        np.testing.assert_allclose(terms,[[.01,.29,0,0,.26,.24],[0,0,0,.05,0,0]])

    def test_brute_force_states(self):
        rng=np.random.default_rng(39)
        base=rng.normal(size=(8,128,5)).astype(np.float16)
        fresh=rng.normal(size=(8,6,5)).astype(np.float16)
        slots=np.stack([rng.choice(128,size=6,replace=False) for _ in range(8)])
        masks=np.arange(8)
        query=torch.tensor(rng.normal(size=(7,5)))
        packed=materialize(base,slots,fresh,masks)
        for i in range(8):
            scores=peaks(query@torch.tensor(base[i],dtype=torch.double).T,slots[i],
                         query@torch.tensor(fresh[i],dtype=torch.double).T)
            direct=(query@torch.tensor(packed[i],dtype=torch.double).T).amax(1)
            torch.testing.assert_close(scores[i],direct)
            self.assertEqual((packed[i]!=base[i]).any(1).sum(),2*i.bit_count())

    def test_positive_move_greedy_can_fail(self):
        gains=np.array([0,3,2,3,2,3,4,3],dtype=float)
        res=searches(gains)
        self.assertEqual(res["greedy"],1)
        self.assertEqual(res["exhaustive"],6)
        self.assertEqual(res["double_move"],6)
        self.assertTrue(all(i==0 for i in searches(np.zeros(8)).values()))

    def test_one_edited_representative(self):
        q=np.eye(3)
        original=np.array([[1.,0,0],[1.,0,0],[0,1,0]])
        replacements=np.eye(3)[[2,2,0]]
        members=np.arange(3)
        changes=alternatives(q,original,replacements,members)
        for i in members:
            copy=original.copy()
            copy[i]=replacements[i]
            self.assertEqual(changes[i],(q@copy.T).max(1).sum()-(q@original.T).max(1).sum())

    def test_excluded_intent_keeps_unseen_page(self):
        utility=np.array([[0,1,2],[0,0,0],[0,2,1]])
        result=choices(utility,np.array([True,True,False]))
        np.testing.assert_array_equal(result,[[1,0,1],[2,0,2],[2,0,1]])


if __name__=="__main__":
    unittest.main()
