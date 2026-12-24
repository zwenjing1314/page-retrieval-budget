"""Small role and isolation fixtures plus independent checks of saved summaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .audit_role_cycles import cycles
from .audit_role_support import coefficient_check, role_counts
from .audit_training_isolation import run
from .utils.files import load


def example(query, positives, negatives):
    def pages(keys):
        return [dict(doc_name=d, page_id=p) for d, p in keys]
    return dict(query=query, positive_passages=pages(positives), negative_passages=pages(negatives))


class RoleSupportTests(unittest.TestCase):
    def test_multisource(self):
        with TemporaryDirectory(dir="runs") as tmp:
            root = Path(tmp)
            out = root / "out"
            a, b = root / "one.jsonl", root / "two.jsonl"
            x, y, z = ("doc", 0), ("doc", 1), ("other", 0)
            rows = [example("Sales 2002", [x], [x, y]), example("Sales 2003", [x, z], [y]),
                    example("new", [y], [x]), example("more", [y], [x]),
                    example("New", [y], [x]), example("Sales 2002", [y], [x]),
                    example("none", [], [x]), example("third", [("third", 0)], [x])]
            a.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8-sig")
            b.write_text(json.dumps(example(" sales   2002 ", [("DOC", "0")], [])), encoding="utf8")
            run(out, [a, b])
            details = load(out / "isolation.json")
            first = load(out / "original/one.json")["summary"]
            self.assertEqual(first["overlap_in_row"], 1)
            self.assertEqual(first["ambiguous_across_rows"], 2)
            self.assertEqual(first["dual_two"], 1)
            self.assertEqual(details["sources"]["one"]["same_dual2_pages"], 1)
            self.assertEqual(details["overlap"][0]["question_keys"], 1)
            self.assertEqual(details["overlap"][0]["document_page_keys"], 1)
            self.assertEqual(details["positive_links_only"]["count"], 3)
            self.assertEqual(details["with_text_and_name_alerts"]["count"], 2)
            self.assertEqual(len(details["numeric_templates"]), 1)
            self.assertIsNone(details["sources"]["two"]["effective_documents"])
            with self.assertRaises(FileExistsError):
                run(out, [a, b])
            with self.assertRaises(ValueError):
                run(root / "missing", [a, root / "absent.jsonl"])
            self.assertFalse((root / "missing").exists())

    def test_missing_is_unknown(self):
        self.assertIsNone(role_counts([dict(positive_groups=2, other_hard_groups=None)])["dual2"])

    def test_cycle_support(self):
        stats, flags, two = cycles(5, np.array([0, 1, 2, 2, 3, 4, 4]),
                                  np.array([1, 2, 0, 3, 4, 3, 3]))
        self.assertEqual(stats["two_way_page_pairs"], 1)
        self.assertEqual(stats["components"], [3, 2])
        np.testing.assert_array_equal(flags, [1, 1, 1, 0, 1, 1, 1])
        np.testing.assert_array_equal(two, [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(cycles(2, np.array([], int), np.array([], int))[0]["cycle_occurrences"], 0)

    def test_row_balance(self):
        pos = np.eye(2, dtype=bool)
        neg = ~pos
        self.assertEqual(coefficient_check(pos, neg)["row_l1"], 0)
        self.assertEqual(coefficient_check(pos[:, :1], neg[:, :1])["row_l1"], 2)
        self.assertIsNone(coefficient_check(pos, pos & False))

    def test_saved_roles(self):
        observed = load("runs/role-support/summary.json")["datasets"]
        graph = load("runs/role-cycles/cycles.json")["datasets"]
        for name, folder, source in [("economics", "economics-fixed-128", "economics"),
                                     ("shift", "shift-retrieval", "shiftproject_test")]:
            old = observed[source]["boundary"]
            with np.load(f"runs/angular-diagnostics/{name}/scores.npz") as z:
                keys, truth, group, ward = (z[k] for k in ("keys", "truth", "group", "ward128"))
            ranks = load(f"runs/{folder}/full-rankings.json")
            edges, adjacency, failed = [], {}, {}
            for i, key in enumerate(keys):
                order = ranks[key]["top100"]
                for p in order[:5]:
                    for r in order[5:10]:
                        if truth[i, p] and not truth[i, r]:
                            bad = ward[i, r] - ward[i, p] > 2e-5
                            edges.append((p, r, bad))
                            adjacency.setdefault(p, set()).add(r)
                            if bad:
                                failed.setdefault(p, []).append(group[i])
            def reaches(r, p):
                seen, bag = set(), [r]
                while bag:
                    d = bag.pop()
                    if d == p:
                        return True
                    if d not in seen:
                        seen.add(d)
                        bag.extend(adjacency.get(d, ()))
                return False
            active = [bool(bad) for p, r, bad in edges if reaches(r, p)]
            self.assertEqual(len(active), graph[name]["cycle_occurrences"])
            self.assertEqual(sum(active), graph[name]["errors_on_cycle"])
            repeated = [g for g in failed.values() if len(set(g)) >= 2]
            self.assertEqual(len(repeated), old["repeated_error_pages"])
            self.assertEqual(sum(map(len, repeated)), old["errors_on_repeated_error_pages"])
