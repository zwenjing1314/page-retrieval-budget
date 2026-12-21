"""Offline checks for the frozen ColPali retrieval path."""
import unittest

import torch

from src.compression import WardPool
from src.models import page_tokens, query_tokens
from src.scoring import maxsim
from training.src.compression import maxsim as training_maxsim
from training.src.compression import page_representations


class RetrievalTests(unittest.TestCase):
    def test_visual_selection_preserves_page_order(self):
        outputs = torch.arange(24, dtype=torch.bfloat16).reshape(2, 4, 3)
        ids = torch.tensor([[9, 1, 9, 9], [2, 9, 9, 0]])
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]])
        expected = page_representations(
            outputs, {"doc_input_ids": ids, "doc_attention_mask": mask}, 9, expected_patches=2
        )
        torch.testing.assert_close(page_tokens(outputs, ids, mask, 9, 2), expected)
        mask[1, 1] = 0
        with self.assertRaises(ValueError):
            page_tokens(outputs, ids, mask, 9, 2)

    def test_query_uses_only_attention_mask(self):
        raw = torch.tensor([[1, 0], [0, 1], [7, 8]], dtype=torch.float16)
        tokens = query_tokens(raw, torch.tensor([1, 1, 0]))
        torch.testing.assert_close(tokens, torch.eye(2))
        with self.assertRaises(ValueError):
            query_tokens(raw, torch.zeros(3))

    def test_ward_exact_capacity_and_normalization(self):
        rng = torch.Generator().manual_seed(7)
        page = torch.randn(1024, 128, generator=rng)
        for k in (34, 64, 128):
            with self.subTest(k=k):
                pooled = WardPool(k)(page)
                self.assertEqual(pooled.shape, (k, 128))
                torch.testing.assert_close(pooled.norm(dim=-1), torch.ones(k))

    def test_block_scoring_keeps_negative_matches_and_last_page(self):
        query = torch.eye(2)
        pages = torch.tensor([[[1, 0], [0, 1]], [[-1, -2], [-3, -1]], [[1, 0], [1, 0]]]).half()
        expected = torch.tensor([2., -2., 1.])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scores = maxsim(query, pages, block_size=2)
        torch.testing.assert_close(scores, expected)
        torch.testing.assert_close(scores, training_maxsim(query[None], pages)[0])
        with self.assertRaises(ValueError):
            maxsim(query, pages[:, :0])
