import math
import unittest

from src.audit_collections import profile
from src.evaluation.graded import graded_metrics, from_positions


class CollectionTests(unittest.TestCase):
    def test_multi_page_competition(self):
        info = profile({1:"a",2:"a",3:"a",4:"b"}, {"q":{1,2},"r":{4}})
        self.assertEqual(info["at_least"][1],1)
        self.assertEqual(info["other_quantiles"][2],.5)
        self.assertEqual(info["positives"],{2:1,1:1})
        self.assertEqual(info["labeled_pages"],3)

    def test_disallow_unmapped_page(self):
        with self.assertRaises(ValueError):
            profile({1:"a"},{"q":{2}})

    def test_linear_gain_and_multiple_positives(self):
        grades = {8:2,7:1}
        order = [7,3,8,1,9]
        m = graded_metrics(order,grades)
        self.assertAlmostEqual(m["nDCG@5"], 2/(2+1/math.log2(3)))
        self.assertEqual(m["Recall@5"],1.)
        ref = from_positions({p:i+1 for i,p in enumerate(order)},grades)
        for k in m:
            self.assertAlmostEqual(m[k],ref[k])

    def test_top_cutoff(self):
        order = list(range(1,101))
        grades = {5:1,6:2,101:1}
        m = graded_metrics(order,grades)
        self.assertEqual(m["Recall@5"],1/3)
        self.assertEqual(m["Recall@10"],2/3)
        self.assertEqual(m["Recall@100"],2/3)
        for k,v in from_positions({i:i for i in range(1,102)},grades).items():
            self.assertAlmostEqual(m[k],v)

    def test_disallow_bad_labels(self):
        for g in ({},{1:0},{2:3}):
            with self.assertRaises(ValueError):
                graded_metrics([1,2],g)
        with self.assertRaises(ValueError):
            graded_metrics([1,1],{1:1})
