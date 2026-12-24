"""Disjoint, capacity-neutral regroupings of a Euclidean Ward frontier."""
import numpy as np
from scipy.cluster.hierarchy import linkage
import torch

from .ward_edits import unit, cluster_means


def partition(x, k):
    n = len(x)
    tree = linkage(x, method="ward", metric="euclidean")
    leaves = [[i] for i in range(n)]
    active = set(range(n))
    for a, b in tree[:n-k, :2].astype(int):
        active.remove(a)
        active.remove(b)
        active.add(len(leaves))
        leaves.append(sorted(leaves[a] + leaves[b]))
    labels = np.empty(n, dtype=np.int64)
    parts = {}
    for i, node in enumerate(sorted(active, key=lambda t: leaves[t][0])):
        labels[leaves[node]] = i
        if node >= n:
            parts[i] = [leaves[int(j)] for j in tree[node-n, :2]]
    assert len(active) == k and np.all(np.bincount(labels) > 0)
    return labels, parts


def proposals(x, labels, parts, cfg):
    sizes = np.bincount(labels)
    means = np.zeros((len(sizes), x.shape[1]), dtype=np.float64)
    np.add.at(means, labels, x)
    means /= sizes[:, None]
    norm = np.linalg.norm(means, axis=1)
    dirs = means / norm[:, None]
    sim = dirs @ dirs.T
    np.fill_diagonal(sim, -np.inf)
    near = np.argsort(-sim, axis=1, kind="stable")[:, :cfg["wide_neighbors"]]
    rows = []
    for i, pair in parts.items():
        # Move one child to a neighbor. The other child becomes a standalone group.
        costs = []
        for child in pair:
            z = x[child].mean(0)
            m = len(child)
            join = m*sizes[near[i]]/(m+sizes[near[i]])
            release = m*sizes[i]/(sizes[i]-m)
            costs.append(join*((means[near[i]]-z)**2).sum(1) - release*((means[i]-z)**2).sum())
        for rank, j in enumerate(near[i]):
            side = int(costs[1][rank] < costs[0][rank])
            rows.append((float(costs[side][rank]), i, int(j), side, rank))
    narrow = sorted(r for r in rows if r[-1] < cfg["neighbors"])
    wide = sorted(rows, key=lambda r: (norm[r[1]], r))
    return narrow, wide


def disjoint(rows, size):
    selected, used = [], set()
    for delta, i, j, side, rank in rows:
        if i not in used and j not in used:
            selected.append((i, j, side, delta, rank))
            used.update([i, j])
            if len(selected) == size:
                break
    if len(selected) != size:
        raise ValueError("Insufficient independent blocks, do not drop the page")
    return selected


def build(page, baseline, cfg, rng):
    x = unit(page.float())
    raw = x.cpu().double().numpy()
    k = len(baseline)
    labels, parts = partition(raw, k)
    assert torch.equal(cluster_means(x, labels, k), baseline)
    narrow, wide = proposals(raw, labels, parts, cfg)
    m = cfg["blocks"]
    pools = dict(minimum_sse=disjoint(narrow, m),
                 random_near=disjoint(rng.permutation(np.array(narrow[:cfg["random_pool"]], dtype=object)).tolist()
                                      + narrow[cfg["random_pool"]:], m),
                 dispersed=disjoint(wide, m))
    results = {}
    for name, blocks in pools.items():
        changed = labels.copy()
        slots = []
        for i, j, side, _, _ in blocks:
            changed[parts[i][side]] = j
            slots.extend([i, j])
        assert len(set(slots)) == 2*m and np.all(np.bincount(changed, minlength=k) > 0)
        means = cluster_means(x, changed, k)
        outside = np.setdiff1d(np.arange(k), slots)
        assert torch.equal(means[outside], baseline[outside])
        results[name] = (blocks, changed, means[slots].half().cpu().numpy())
    return labels, results


def materialize(base, slots, replacements, masks):
    rows = base.copy()
    bits = ((masks[:, None] >> np.arange(slots.shape[1]//2)) & 1).repeat(2, axis=1)
    p, j = np.nonzero(bits)
    rows[p, slots[p, j]] = replacements[p, j]
    return rows


def best_states(values):
    """Maximize a utility table with ties broken by fewer edits, then mask."""
    keys = sorted(range(len(values)), key=lambda i: (i.bit_count(), i))
    return keys[int(np.argmax(values[keys]))]


def searches(utility):
    n = len(utility)
    m = n.bit_length() - 1
    assert n == 1 << m
    singles = [1 << i for i in range(m)]
    doubles = [a | b for a in singles for b in singles if a < b]

    def improve(start, steps, forward=False):
        cur = start
        while True:
            options = [cur ^ move for move in steps if not forward or not (cur & move)]
            if not options:
                return cur
            nxt = min(options, key=lambda i: (-utility[i], i.bit_count(), i))
            if utility[nxt] <= utility[cur] + 1e-12:
                return cur
            cur = nxt

    greedy = improve(0, singles, True)
    reversible = improve(greedy, singles)
    moves = singles + doubles
    local = [improve(start, moves) for start in [0, reversible, n-1, *singles]]
    strong = min(local, key=lambda i: (-utility[i], i.bit_count(), i))
    return dict(static=sum(i for i in singles if utility[i] > utility[0] + 1e-12),
                greedy=greedy, reversible=reversible, double_move=improve(0, moves),
                multistart=strong, exhaustive=best_states(utility))
