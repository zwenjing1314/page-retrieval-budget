"""Exact single-query MaxSim for dense page indexes."""

import torch


def maxsim(query, pages, block_size=32):
    """Score [tokens, dim] against [pages, vectors, dim] in page order."""
    if query.ndim != 2 or pages.ndim != 3 or query.shape[-1] != pages.shape[-1]:
        raise ValueError("Expected query and page vectors with matching dimensions")
    if not query.numel() or not pages.numel() or block_size < 1:
        raise ValueError("Query, index and page block must be nonempty")
    scores = []
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = query.float()
        for block in pages.split(block_size):
            similarities = q @ block.float().transpose(1, 2)
            scores.append(similarities.amax(-1).sum(-1))
    return torch.cat(scores)
