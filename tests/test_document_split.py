"""Check group construction and exclusion without loading any benchmark."""
from unittest import TestCase

from src.prepare_split import conflicts, partition


def sample(i, doc, key, phash):
    return dict(row=i, doc=doc, key=key, query=key, topic="topic", hash=phash,
                rgb=str(i), blocked=[], image_filename=str(i))


class DocumentSplitTests(TestCase):
    def test_connected_documents_move_together(self):
        rows = [sample(1, "left", "same", 0), sample(2, "center", "same", 15),
                sample(3, "center", "other", 255), sample(4, "right", "different", 254)]
        groups, edges = conflicts(rows, 1)
        self.assertEqual(len(set(groups.values())), 1)
        self.assertEqual(len(edges), 2)
        rows[-1]["blocked"] = ["external_near_image"]
        selected, decisions, _, _ = partition(rows, self.config(), 9)
        self.assertFalse(any(selected.values()))
        self.assertTrue(all("external_near_image" in r["reasons"] for r in decisions))

    def config(self):
        return dict(calibration_per_topic=1, development_per_topic=1,
                    context_dependent_query_rows=[], max_hamming_distance=1)

    def test_selection_is_stable_and_skips_context_dependent_rows(self):
        rows = [sample(i, str(i), str(i), i * 257) for i in range(4)]
        config = dict(self.config(), context_dependent_query_rows=[1])
        selected = partition(rows, config, 3)[0]
        self.assertEqual(selected, partition(list(reversed(rows)), config, 3)[0])
        self.assertEqual([len(v) for v in selected.values()], [1, 1, 1])
        self.assertEqual({r["row"] for items in selected.values() for r in items}, {0, 2, 3})
