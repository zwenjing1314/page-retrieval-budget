"""One Ward frontier exchange or one within-cluster representative substitution."""
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage
import torch


def unit(x):
    norms = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid vector")
    return x / norms


def cluster_means(x, labels, k):
    ids = torch.as_tensor(labels, device=x.device)
    sums = x.new_zeros((k, x.size(1))).index_add_(0, ids, x)
    return unit(sums / torch.bincount(ids, minlength=k)[:, None]).half().float()


def frontier(x, k):
    """Return leaf sets at the exact cut, partners of next merge and eligible splits."""
    n = len(x)
    if not 2 <= k < n:
        raise ValueError("Invalid cut")
    tree = linkage(x.cpu().double().numpy(), method="ward", metric="euclidean")
    leaves = {i: [i] for i in range(n)}
    active = set(leaves)
    for t, row in enumerate(tree[:n-k]):
        a, b = map(int, row[:2])
        active.remove(a)
        active.remove(b)
        active.add(n+t)
        leaves[n+t] = sorted(leaves[a]+leaves[b])
    nodes = sorted(active, key=lambda node: leaves[node][0])
    merge = sorted(nodes.index(int(i)) for i in tree[n-k, :2])
    labels = np.full(n, -1, dtype=np.int64)
    children = []
    splits = []
    for i, node in enumerate(nodes):
        labels[leaves[node]] = i
        if node >= n and i not in merge:
            splits.append(i)
            children.extend(leaves[int(j)] for j in tree[node-n, :2])
    assert (labels >= 0).all() and len(np.unique(labels)) == k
    assert sorted(z for part in children for z in part) == np.flatnonzero(np.isin(labels, splits)).tolist()
    return labels, merge, splits, [leaves[nodes[i]] for i in merge], children


def errors(peaks, target, weights):
    return ((peaks - target).abs().double() * weights).sum(dim=-1)


def alternatives(scores, removed, inserted, target, weights):
    """For every edit use second best only where its deleted row supplied the maximum."""
    top, indices = scores.topk(2, dim=0)
    dropped = torch.as_tensor(removed, device=scores.device, dtype=torch.long)
    keep = torch.where(dropped[:, None] == indices[0], top[1], top[0])
    return errors(torch.maximum(keep, inserted), target, weights)


@dataclass
class Edits:
    baseline: torch.Tensor
    merge: list
    merged: torch.Tensor
    splits: list
    children: torch.Tensor
    labels: np.ndarray
    members: np.ndarray
    originals: torch.Tensor

    def materialize(self, kind, index):
        result = self.baseline.clone()
        if index is None:
            return result
        if kind == "cut":
            a, b = self.merge
            s = self.splits[index]
            assert len({a, b, s}) == 3
            result[a] = self.merged
            result[b], result[s] = self.children[2*index:2*index+2]
        elif kind == "member":
            patch = self.members[index]
            result[self.labels[patch]] = self.originals[patch]
        else:
            raise ValueError(kind)
        return result

    def losses(self, queries, weights, target):
        scores = self.baseline @ queries.T
        base = errors(scores.amax(0), target, weights)
        a, b = self.merge
        after = scores.clone()
        after[a] = self.merged @ queries.T
        after[b] = -torch.inf
        additions = (self.children @ queries.T).reshape(len(self.splits), 2, len(queries)).amax(1)
        cuts = alternatives(after, self.splits, additions, target, weights)
        replacements = alternatives(scores, self.labels[self.members],
                                    (self.originals @ queries.T)[self.members], target, weights)
        return base.item(), {"cut": cuts.cpu().numpy(), "member": replacements.cpu().numpy()}


def prepare(page, k):
    x = unit(page.float())
    labels, merge, splits, partners, children = frontier(x, k)
    means = cluster_means(x, labels, k)
    pool = partners[0]+partners[1]
    assigned = np.zeros(len(page), dtype=np.int64)
    for j, part in enumerate(children, 1):
        assigned[part] = j
        pool.extend(part)
    pool.sort()
    assert len(pool) == len(set(pool))
    extra = cluster_means(x[pool], assigned[pool], 1+len(children))
    members = np.flatnonzero(np.bincount(labels)[labels] > 1)
    return Edits(means, merge, extra[0], splits, extra[1:], labels, members, x.half().float())


def best(base, values):
    if not np.isfinite(base) or not np.isfinite(values).all():
        raise ValueError("Invalid loss")
    if not len(values):
        return None
    i = int(np.argmin(values))
    return i if values[i] < base else None
