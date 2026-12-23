"""Measurements at a fixed reference top-five boundary."""
import numpy as np


def discounted_change(reference, order, positives):
    """Exact normalized DCG difference for entrants/exits and shared positives."""
    gains = 1/np.log2(np.arange(2,7))
    denom = gains[:len(positives)].sum()
    if not denom:
        raise ValueError("No relevant pages")
    def credits(top):
        return {page: value/denom for page,value in zip(top[:5],gains) if page in positives}
    old, new = credits(reference), credits(order)
    entered = sum(float(new[i]) for i in new.keys()-old.keys())
    left = sum(float(old[i]) for i in old.keys()-new.keys())
    shared = sum(float(new[i]-old[i]) for i in old.keys() & new.keys())
    return dict(entered=entered, exited=-left, shared=shared)


def boundary(reference, scores, order, positives):
    """Every reference pair contributes once, regardless of the new ranking."""
    top = sorted(reference, key=lambda i: (-reference[i], i))[:10]
    if len(top) != 10:
        raise ValueError("At least ten pages required")
    rank = {v:i for i,v in enumerate(order)}
    error, flips, count, harmful = 0., 0, 0, 0
    for a in top[:5]:
        for b in top[5:]:
            error += abs((reference[a]-reference[b])-(scores[a]-scores[b]))
            changed = rank[a] > rank[b]
            flips += changed
            if a in positives and b not in positives:
                count += 1
                harmful += changed
    a,b = top[4:6]
    return dict(margin_mae=error/25, flips=flips, eligible=count, harmful=harmful,
                gap=reference[a]-reference[b], swapped=int(rank[a] > rank[b]),
                gap_error=abs((reference[a]-reference[b])-(scores[a]-scores[b])))


def offset(full, compressed, lengths):
    """Per-token mean residual under calibration queries, centered over pages."""
    if full.shape != compressed.shape or full.shape[0] != len(lengths) or min(lengths) <= 0:
        raise ValueError("Invalid calibration arrays")
    values = ((full.astype(np.float64)-compressed)/np.asarray(lengths)[:,None]).mean(0)
    return (values-values.mean()).astype("<f4")
