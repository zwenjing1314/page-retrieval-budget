"""Structural and saved-output checks for the role and angular diagnostics."""
import unittest
from pathlib import Path
import numpy as np

from .audit_training_roles import audit
from .audit_action_range import groups
from .utils.files import load,digest
from .evaluation.graded import graded_metrics


class RoleTests(unittest.TestCase):
    def test_weak_negative_filter(self):
        def question(q,pos,neg):
            def page(p):
                return dict(doc_name="report",page_id=p)
            return dict(query=q,positive_passages=list(map(page,pos)),negative_passages=list(map(page,neg)))
        report=audit([question("a",[0,1],[1,2]),question(" A ",[2],[0]),question("b",[2],[1])])
        self.assertEqual(report["summary"]["overlap_in_row"],1)
        self.assertEqual(report["summary"]["dual"],1)
        self.assertEqual(report["summary"]["ambiguous_across_rows"],2)
        self.assertEqual(report["summary"]["dual_two"],0)

    def test_components(self):
        self.assertEqual(groups("abcd",["ab","cb"]),[["a","b","c"],["d"]])

    def test_readback(self):
        for name in ("economics","shift"):
            root=Path("runs/angular-candidates")/name
            out=Path("runs/angular-diagnostics")/name
            table=dict(np.load(out/"scores.npz"))
            details=load(out/"summary.json")
            states=dict(np.load(root/"states.npz"))
            for key,info in load(root/"manifest.json")["policies"].items():
                self.assertEqual(digest(root/key/"pages.fp16"), info["sha256"])
                self.assertEqual(sum(f.stat().st_size for f in (root/key).iterdir()),info["bytes"])
                s=table[key]
                ids=np.arange(s.shape[1])
                np.testing.assert_allclose(s,table["ward128"]+table["changes"][:,ids,states[key]],rtol=0,atol=2e-5)
                vals=[]
                for scores,mask in zip(s,table["truth"]):
                    order=sorted(range(len(mask)),key=lambda i:(-scores[i],i))[:100]
                    vals.append(graded_metrics(order,{j:1 for j in np.flatnonzero(mask)})["nDCG@5"])
                angle="0.08" if key.startswith("angle0") else "0.16"
                self.assertAlmostEqual(np.mean(vals),details["angles"][angle]["policies"][key]["ndcg"])

    def test_additive_attribution(self):
        data=load("runs/action-range/economics.json")
        prior=load("runs/representative-transfer/transfer.json")["measures"]
        for key,parts in data["history"].items():
            self.assertAlmostEqual(sum(p["delta"] for p in parts),prior[key]["contrast"]["mean"])


if __name__=="__main__":
    unittest.main()
