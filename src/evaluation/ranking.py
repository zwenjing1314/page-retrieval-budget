"""Exact rankings and paired comparisons for binary relevance."""
import numpy as np


def rank(ids, scores, depth=100):
    if len(ids) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid retrieval scores")
    return np.lexsort((ids, -scores))[:depth]


def binary_metrics(ranked, positives):
    if not positives:
        raise ValueError("Missing positive pages")
    hits = np.array([i in positives for i in ranked], dtype=float)
    metrics = {}
    for k in (5, 10, 100):
        metrics[f"Recall@{k}"] = float(hits[:k].sum() / len(positives))
        if k != 100:
            weights = 1 / np.log2(2 + np.arange(k))
            metrics[f"nDCG@{k}"] = float(weights[:len(hits)] @ hits[:k] / weights[:len(positives)].sum())
    return metrics


def by_intent(rows, groups):
    keys = next(iter(rows.values()))["metrics"]
    per_intent = []
    for group in groups:
        members = [rows[str(qid)]["metrics"] for qid in group["query_ids"].values()]
        per_intent.append({key: float(np.mean([row[key] for row in members])) for key in keys})
    return per_intent, {key: float(np.mean([row[key] for row in per_intent])) for key in keys}


def paired(values, baseline, protocol):
    delta = np.asarray(values) - np.asarray(baseline)
    if delta.ndim != 1 or not delta.size or not np.isfinite(delta).all():
        raise ValueError("Invalid paired observations")
    rng = np.random.default_rng(protocol["seed"])
    samples = rng.integers(len(delta), size=(protocol["repetitions"], len(delta)))
    interval = np.quantile(delta[samples].mean(axis=1), protocol["quantiles"])
    return dict(mean=float(delta.mean()), interval=interval.tolist(),
                improved=int(sum(delta > 1e-12)), tied=int(sum(abs(delta) <= 1e-12)),
                worsened=int(sum(delta < -1e-12)))
