"""Mechanism fixtures and consistency checks for the sealed retrieval evidence."""
from pathlib import Path
import re
import unittest

import numpy as np
import torch

from .analyze_shared_actions import local_gains, select
from .audit_nested_actions import nested_actions
from .audit_shared_results import binary_ndcg5
from .build_angular_probes import response
from .build_shared_candidates import proposals, span_scores, CONFIG
from .screen_role_annotations import normalized_key, roles
from .utils.files import load, digest


class SharedActions(unittest.TestCase):
    def test_insert_all_ranks_and_ties(self):
        rng = np.random.default_rng(27)
        scores = rng.integers(-3,4,(8,11)).astype(float)
        truth = rng.random(scores.shape) < .3
        truth[:,0] = True
        order = np.argsort(-scores,kind="stable")
        steps = np.broadcast_to(np.array([0,-7,-1,1,7.]),scores.shape+(5,))
        gains, events, _ = local_gains(scores,order,truth,steps,2e-5)
        self.assertTrue(events[:,4].any())
        for i,p,k in np.ndindex(gains.shape):
            row = scores[i].copy()
            row[p] += steps[i,p,k]
            top = sorted(range(len(row)),key=lambda j:(-row[j],j))
            self.assertAlmostEqual(gains[i,p,k],binary_ndcg5(top,truth[i])-binary_ndcg5(order[i],truth[i]))

    def test_conflict_no_edit_and_joint_winner(self):
        gains = np.array([[[0.,.1,-.1],[0,.1,.1]],[[0,-.1,.1],[0.,.1,-.2]]])
        info,chosen,local,_,_ = select(gains,np.array([[2,1],[2,1]]),np.ones(2,bool),
                np.arange(2),np.eye(2),np.ones((2,2),bool),1e-12)
        np.testing.assert_array_equal(chosen,[0,1])
        np.testing.assert_allclose(local[:,1:3],[[.1,0],[.1,.1]])
        self.assertEqual(info["conflict_pages"],1)

    def test_nested_choice(self):
        actions,values = nested_actions(np.array([[0,-.2,.1,.3],[0,0,.4,.5]]),
                np.array([[3,2,1],[1,2,3]]),np.array([1,0]),np.array([[0,0,1],[1,1,0]]),1e-12)
        np.testing.assert_array_equal(actions["same_slot"],[2,0])
        np.testing.assert_allclose(values,[[-.2,0,0,.1,.3],[0,0,0,0,.5]])

    def test_insufficient_pool(self):
        out = proposals(load(CONFIG),1,np.arange(15),np.arange(60).reshape(15,4),list(range(16)),np.ones(15))
        self.assertTrue(all(np.all(v == -1) for k,v in out.items() if k!="original"))

    def test_span_and_outside_maximum(self):
        t = torch.tensor([[1.,0.,0.]],dtype=torch.float64)
        result, = span_scores(t,torch.ones(1,dtype=torch.float64),np.eye(3),[.16])
        np.testing.assert_allclose(result,0.,atol=1e-12)
        result, = span_scores(t,torch.ones(1,dtype=torch.float64),np.eye(3)[1:],[.16])
        np.testing.assert_allclose(result,np.sin(.16))

    @unittest.skipUnless(torch.cuda.is_available(),"requires original CUDA scoring environment")
    def test_winner_tie(self):
        ref = torch.tensor([[1.,0.],[1.,0.],[0.,1.]],device="cuda")
        tokens = torch.eye(2,device="cuda")
        _,delta = response(tokens,ref,np.array([0,1,2]),np.zeros((3,2),np.float16))
        np.testing.assert_allclose(delta.cpu().numpy(),[[0,0,0],[0,0,-1]])

    def test_duplicates(self):
        pairs = [(q,"doc","1","2",i) if i<2 else (q,"doc","2","1",i)
                 for i,q in enumerate(["Revenue 12?","REVENUE 13?","loss","age"])]
        self.assertEqual(roles(pairs,str)[0]["dual2"],2)
        self.assertEqual(roles(pairs,lambda q:re.sub(r"\d+","#",normalized_key(q)))[0]["dual2"],0)

    def test_evidence(self):
        cfg = load(CONFIG)
        self.assertEqual(cfg["seeds"],[11,23,37,53,71])
        for name in cfg["sources"]:
            s = load(Path("runs/shared-edits")/name/"manifest.json")
            expected = {f"{k}_{ai}{suffix}" for ai in range(len(cfg["angles"])) for k in cfg["deploy"]
                        for suffix in [""]+([f"_random_{i}" for i in cfg["seeds"]] if k in cfg["matched_random"] else [])}
            self.assertEqual(expected,set(s["policies"]))
            check = load(Path("runs/shared-scores")/name/"summary.json")
            self.assertEqual(expected,set(check["scans"]))
            self.assertEqual(sum(v["top_errors"] for v in check["scans"].values()),0)
            summary = load(Path("runs/nested-actions")/name/"summary.json")
            self.assertEqual(digest(Path("runs/nested-actions")/name/"diagnostics.npz"),summary["sha256"])
        for f in ["runs/roles-pilot/manifest.json","runs/shared-check/summary.json","runs/roles-screen/summary.json"]:
            for path,expected in load(f)["hashes"].items():
                self.assertEqual(digest(Path(path)),expected,path)

    def test_placeholder_blinding(self):
        folder = Path("runs/roles-pilot")
        secret = load(folder/"private/key.json")
        cards = load(folder/"blind/forms.json")
        self.assertEqual(len(set(row["component"] for row in secret.values())),30)
        self.assertEqual(len(cards),sum(len(v["items"]) for v in secret.values()))
        for card in cards:
            self.assertFalse({"recorded_role","doc","page","query_id"} & card.keys())
            self.assertIn(card["card"],secret[card["image_ref"]]["items"])
            self.assertIsNone(card["judgment"])


if __name__ == "__main__":
    unittest.main()
