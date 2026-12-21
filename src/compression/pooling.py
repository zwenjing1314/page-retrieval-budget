"""Single-page pruning and pooling in projected token order."""
import numpy as np
import torch


def _unit(vectors):
    x = vectors.float()
    lengths = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Nonfinite or zero vector")
    return x / lengths


def random_prune(page, capacity, rng):
    """Keep original vectors without replacement, preserving row order."""
    if not 1 <= capacity <= len(page):
        raise ValueError("Invalid pruning capacity")
    indices = np.sort(rng.choice(len(page), size=capacity, replace=False))
    return page.index_select(0, torch.as_tensor(indices, device=page.device))


def sequential_mean(page, capacity):
    """Split in order, assigning a possible remainder to the first groups."""
    if not 1 <= capacity <= len(page):
        raise ValueError("Invalid pooling capacity")
    x = _unit(page)
    if len(x) % capacity == 0:
        means = x.reshape(capacity, -1, x.shape[-1]).mean(dim=1)
    else:
        means = torch.stack([part.mean(dim=0) for part in x.tensor_split(capacity)])
    return _unit(means)


def spatial_mean(page, grid, block):
    """Pool disjoint rectangles in row-major order."""
    h, w = grid
    bh, bw = block
    if min(h, w, bh, bw) <= 0 or len(page) != h*w or h % bh or w % bw:
        raise ValueError("Blocks must tile the grid exactly")
    x = _unit(page).reshape(h // bh, bh, w // bw, bw, -1)
    return _unit(x.mean(dim=(1, 3)).reshape(-1, page.shape[-1]))
