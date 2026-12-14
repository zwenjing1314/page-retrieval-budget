"""Hierarchical Clustering Pooling implemented from the 2026 paper definition.

Independent SciPy implementation, not the authors' experiment code. The Ward
observations are normalized original embeddings, never distance profiles.
"""
import hashlib
import time
import numpy as np
from scipy.cluster.hierarchy import linkage, is_valid_linkage


def normalized_input(vectors):
    x = np.array(vectors, dtype=np.float32, order='C', copy=True)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite embedding matrix with at least two rows')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(norm > 0):
        raise ValueError('Zero-norm input token')
    x /= norm
    return x


def exact_k_cut(tree, n, k):
    """Replay exactly n-k binary merges in linkage-row order, including ties.

    SciPy decides equal-cost merges for the fixed input order/version. We do
    not merge a whole equal-height level (which could give fewer than k groups).
    Labels are canonicalized by each group's minimum original token index.
    """
    if not 1 <= k <= n:
        raise ValueError('Invalid K')
    parent = np.arange(n, dtype=np.int32)
    node_leaf = np.arange(2*n-1, dtype=np.int32)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for step in range(n-k):
        left, right = (int(v) for v in tree[step, :2])
        assert left < n+step and right < n+step
        a, b = root(int(node_leaf[left])), root(int(node_leaf[right]))
        assert a != b
        lo, hi = sorted((a, b))
        parent[hi] = lo
        node_leaf[n+step] = lo
    roots = np.array([root(i) for i in range(n)], dtype=np.int32)
    _, labels = np.unique(roots, return_inverse=True)
    labels = labels.astype(np.int32)
    assert len(np.unique(labels)) == k
    return labels


def pool(vectors, k):
    begin = time.perf_counter()
    x = normalized_input(vectors)
    t = time.perf_counter()
    # Explicit float64 observations make SciPy's numerical working precision
    # clear; their values were normalized in FP32 above.
    observations = np.asarray(x, dtype=np.float64, order='C')
    tree = linkage(observations, method='ward', metric='euclidean', optimal_ordering=False)
    linkage_seconds = time.perf_counter()-t
    assert is_valid_linkage(tree, throw=True)
    assert np.isfinite(tree).all() and np.all(np.diff(tree[:, 2]) >= 0)
    labels = exact_k_cut(tree, len(x), k)
    sizes = np.bincount(labels, minlength=k).astype(np.int32)
    assert sizes.shape == (k,) and (sizes > 0).all() and sizes.sum() == len(x)
    raw = np.stack([x[labels == i].mean(axis=0, dtype=np.float32) for i in range(k)])
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if not np.isfinite(raw).all() or not np.all(norms > 0):
        raise ValueError('Nonfinite or zero-norm cluster mean; no substitute vector allowed')
    representatives = (raw / norms).astype(np.float16)
    stored_norms = np.linalg.norm(representatives.astype(np.float32), axis=1)
    assert representatives.shape == (k, x.shape[1]) and np.isfinite(representatives).all()
    assert np.max(np.abs(stored_norms-1)) <= 0.005
    merges = len(x)-k
    last = float(tree[merges-1, 2]) if merges else None
    following = float(tree[merges, 2]) if merges < len(tree) else None
    arrays = dict(pooled=representatives, raw_means=raw, labels=labels, group_sizes=sizes, linkage=tree)
    stats = dict(k=k, shape=list(representatives.shape), dtype=str(representatives.dtype),
        actual_vectors=k, bare_vector_bytes=representatives.nbytes, input_shape=list(x.shape),
        normalized_input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        input_unit_norm_max_error=float(np.max(np.abs(np.linalg.norm(x, axis=1)-1))),
        raw_mean_norm_min=float(norms.min()), raw_mean_norm_max=float(norms.max()),
        stored_norm_min=float(stored_norms.min()), stored_norm_max=float(stored_norms.max()),
        max_stored_unit_norm_error=float(np.max(np.abs(stored_norms-1))),
        minimum_group_size=int(sizes.min()), maximum_group_size=int(sizes.max()),
        all_tokens_covered_once=True, nonfinite_values=0, empty_clusters=0,
        distinct_stored_vector_rows=int(len(np.unique(representatives, axis=0))),
        merge_count=merges, last_included_merge_height=last, next_excluded_merge_height=following,
        exact_cut_boundary_tie=last is not None and following is not None and last == following,
        cut_boundary_gap=following-last if last is not None and following is not None else None,
        adjacent_equal_merge_heights=int(np.sum(np.diff(tree[:, 2]) == 0)),
        linkage_seconds=linkage_seconds, pooling_seconds=time.perf_counter()-begin)
    return arrays, stats


def independent_mean_check(vectors, arrays):
    """Independent float64 accumulation of members of the saved partition."""
    x = normalized_input(vectors)
    labels, sizes = arrays['labels'], arrays['group_sizes']
    sums = np.zeros(arrays['raw_means'].shape, dtype=np.float64)
    np.add.at(sums, labels, x.astype(np.float64))
    direct = sums / sizes[:, None]
    error = float(np.max(np.abs(direct-arrays['raw_means'])))
    assert error <= 1e-6, error
    stored = (arrays['raw_means'] / np.linalg.norm(arrays['raw_means'], axis=1, keepdims=True)).astype(np.float16)
    assert np.array_equal(stored, arrays['pooled'])
    return error
