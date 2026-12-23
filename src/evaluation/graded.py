"""Graded retrieval measures with linear gains and binary recall."""
from math import log2

import numpy as np


def graded_metrics(order, grades):
    if not grades or any(x not in (1,2) for x in grades.values()):
        raise ValueError("Expected positive grades from the locked scale")
    if len(order)!=len(set(order)):
        raise ValueError("Duplicate ranked pages")
    gains = np.asarray([grades.get(pid,0) for pid in order])
    ideal = np.array(sorted(grades.values(),reverse=True))
    result = {}
    for k in (5,10,100):
        result[f"Recall@{k}"] = float(np.count_nonzero(gains[:k])/len(grades))
        if k <= 10:
            w = 1/np.log2(np.arange(2,k+2))
            result[f"nDCG@{k}"] = float((w[:len(gains)]@gains[:k])/(w[:len(ideal)]@ideal[:k]))
    return result


def from_positions(positions, grades):
    """Independent calculation using the ranks of judged pages only."""
    if not grades or any(g not in (1,2) for g in grades.values()):
        raise ValueError("Invalid grade")
    result = {}
    ordered = sorted(grades.values(),reverse=True)
    for k in (5,10,100):
        hits = [(positions[p],g) for p,g in grades.items() if p in positions and positions[p]<=k]
        result[f"Recall@{k}"] = len(hits)/len(grades)
        if k <= 10:
            actual = sum(g/log2(r+1) for r,g in hits)
            best = sum(g/log2(r+2) for r,g in enumerate(ordered[:k]))
            result[f"nDCG@{k}"] = actual/best
    return result
