"""Original-embedding Euclidean Ward with detached groups and live means.

Not the Light-ColPali authors' verified implementation. No gradient is taken
through the discrete tree. Exact K follows linkage row order, including ties.
"""
import time
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage


def exact_k_labels(tree, n, k):
    if not 1 <= k <= n:
        raise ValueError(f"Require 1 <= K <= N; got {k}, {n}")
    parent = np.arange(n)
    leaf = np.arange(2 * n - 1)
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)
    for step in range(n - k):
        a, b = (root(leaf[int(i)]) for i in tree[step, :2])
        lo, hi = sorted((a, b))
        parent[hi] = lo
        leaf[n + step] = lo
    return np.unique([root(i) for i in range(n)], return_inverse=True)[1]


class WardPool(torch.nn.Module):
    def __init__(self, k=128):
        super().__init__()
        self.k = k
        self.timings = []

    def forward(self, vectors):
        if vectors.ndim != 2 or len(vectors) < self.k:
            raise ValueError("Expected one page with at least K valid vectors")
        x = vectors.float()
        norms = x.norm(dim=-1, keepdim=True)
        if not torch.isfinite(x).all() or not (norms > 0).all():
            raise ValueError("Nonfinite or zero input vector")
        x = x / norms
        begin = time.perf_counter()
        observations = x.detach().cpu().double().numpy()
        tree = linkage(observations, method="ward", metric="euclidean")
        labels = torch.as_tensor(exact_k_labels(tree, len(x), self.k), device=x.device)
        self.timings.append(time.perf_counter() - begin)
        counts = torch.bincount(labels, minlength=self.k)
        if len(counts) != self.k or not (counts > 0).all():
            raise AssertionError("Exact nonempty capacity violated")
        means = x.new_zeros((self.k, x.shape[1])).index_add(0, labels, x) / counts[:, None]
        mean_norms = means.norm(dim=-1, keepdim=True)
        if not torch.isfinite(means).all() or not (mean_norms > 0).all():
            raise ValueError("Nonfinite or zero cluster mean; no replacement allowed")
        return means / mean_norms


def select_query_tokens(outputs, inputs, policy="toolkit-id-ge4"):
    # Preserve the historical default; new paired recipes choose explicitly.
    mask = inputs["query_attention_mask"].bool()
    if policy == "toolkit-id-ge4":
        mask = mask & (inputs["query_input_ids"] >= 4)
    elif policy != "attention-only":
        raise ValueError(f"Unknown query mask policy: {policy}")
    if not mask.any(dim=1).all():
        raise ValueError("Query has no valid tokens")
    return outputs.float() * mask.unsqueeze(-1)


def page_representations(outputs, inputs, image_token_id, pool=None, expected_patches=1024):
    masks = (inputs["doc_input_ids"] == image_token_id) & inputs["doc_attention_mask"].bool()
    if not (masks.sum(dim=1) == expected_patches).all():
        raise ValueError(f"Expected exactly {expected_patches} image patches per page")
    pages = [out[mask].float() for out, mask in zip(outputs, masks)]
    return torch.stack([pool(page) if pool is not None else page for page in pages])


def maxsim(queries, pages):
    return torch.einsum("bld,cmd->bclm", queries.float(), pages.float()).amax(-1).sum(-1)
