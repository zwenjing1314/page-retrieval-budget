"""Count which frozen preference occurrences can carry nonnegative balanced weights."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import __version__ as scipy_version
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .utils.files import load, digest


def cycles(n_pages, preferred, competitor, errors=None):
    """A non-loop edge can carry circulation iff it lies inside a nontrivial SCC."""
    if (preferred == competitor).any():
        raise ValueError("Conflicting roles on a single edge")
    graph = csr_matrix((np.ones(len(preferred), dtype=bool), (preferred, competitor)),
                       shape=(n_pages, n_pages))
    _, labels = connected_components(graph, directed=True, connection="strong")
    sizes = np.bincount(labels)
    eligible = labels[preferred] == labels[competitor]
    reciprocal = np.asarray(graph[competitor, preferred]).reshape(-1) if len(preferred) else eligible
    assert not np.any(reciprocal & ~eligible)
    stats = dict(occurrences=len(preferred), unique_edges=int(graph.nnz),
                 components=sorted(sizes[sizes > 1].tolist(), reverse=True),
                 two_way_page_pairs=int(graph.multiply(graph.T).nnz // 2),
                 reciprocal_occurrences=int(reciprocal.sum()), cycle_occurrences=int(eligible.sum()))
    if errors is not None:
        stats.update(errors=int(errors.sum()), errors_on_reciprocal=int((reciprocal & errors).sum()),
                     errors_on_cycle=int((eligible & errors).sum()))
    return stats, eligible, reciprocal


def run(out, support):
    summary = load(support)
    cfg = Path("configs/representative_scope.json")
    inputs = {str(support): digest(support), str(cfg): digest(cfg)}
    assert inputs[str(cfg)] == summary["inputs"][str(cfg)]
    eps = load(cfg)["precision_tolerance"]
    results = {}
    for name in ("economics", "shift"):
        cache = Path("runs/angular-diagnostics") / name / "scores.npz"
        inputs[str(cache)] = digest(cache)
        assert inputs[str(cache)] == summary["inputs"][str(cache)]
        with np.load(cache, allow_pickle=False) as z:
            truth, ward, keys, group = (z[k] for k in ("truth", "ward128", "keys", "group"))
            order = np.argsort(-z["full"], kind="stable")
        rows = []
        for i, ranking in enumerate(order):
            for p in ranking[:5]:
                if truth[i, p]:
                    rows.extend((i, p, r) for r in ranking[5:10] if not truth[i, r])
        q, p, r = np.asarray(rows).T
        errors = ward[q, p] - ward[q, r] < -eps
        stats, eligible, reciprocal = cycles(truth.shape[1], p, r, errors)
        old = summary["datasets"]["shiftproject_test" if name == "shift" else name]["boundary"]
        assert (len(rows), int(errors.sum())) == (old["pairs"], old["errors"])
        assert old["boundary_group_conflicts"] == 0
        stats["error_intents_on_cycle"] = len(set(group[q[errors & eligible]]))
        stats["edges_on_cycles"] = [
            dict(query=str(keys[i]), positive=int(a), unjudged=int(b),
                 reversed_by_ward=bool(errors[j]), reciprocal=bool(reciprocal[j]))
            for j, (i, a, b) in enumerate(rows) if eligible[j]]
        results[name] = stats
    out.mkdir(parents=True, exist_ok=False)
    with (out / "cycles.json").open("x", encoding="utf8") as stream:
        json.dump(dict(datasets=results, inputs=inputs, source=digest(Path(__file__)),
                       scipy=scipy_version, numpy=np.__version__, command=sys.argv),
                  stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("support", type=Path)
    args = parser.parse_args()
    run(args.output, args.support)
