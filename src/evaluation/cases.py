"""Predeclared top-five boundary examples and matched comparisons."""
from collections import Counter

import numpy as np

from .ranking import paired


def classify(before, after, positives, delta):
    old, new = before[:5], after[:5]
    lost = [x for x in old if x not in new]
    gained = [x for x in new if x not in old]
    bad = [(p, n) for p in lost if p in positives for n in gained if n not in positives]
    good = [(p, n) for p in gained if p in positives for n in lost if n not in positives]
    facts = dict(harmful_pairs=len(bad), beneficial_pairs=len(good))
    if delta < -1e-12 and bad:
        return "harmful", bad[0], facts
    if delta > 1e-12 and good:
        return "beneficial", good[0], facts
    def positions(top):
        return [(i, x) for i, x in enumerate(top) if x in positives]
    ranked = positions(old)
    if ranked and ranked == positions(new):
        other = next((x for x in before[5:] if x not in new and x not in positives), None)
        if other is not None:
            return "stable", (ranked[-1][1], other), facts
    return "other", None, facts


def select_examples(full, ward, positives, intents, languages):
    counts, results = Counter(), []
    for q in sorted(full, key=lambda x: (languages[x] != "english", int(x))):
        delta = ward[q]["metrics"]["nDCG@5"] - full[q]["metrics"]["nDCG@5"]
        kind, pair, stats = classify(full[q]["top100"], ward[q]["top100"], positives[q], delta)
        counts.update(stats)
        counts[kind] += 1
        counts["better" if delta > 1e-12 else "worse" if delta < -1e-12 else "equal"] += 1
        results.append(dict(qid=q, intent=intents[q], language=languages[q], delta=delta,
                            kind=kind, pair=pair, **stats))
    used, examples = set(), []
    for kind in ("harmful", "beneficial", "stable"):
        own = set()
        for allow_repeat in (False, True):
            for row in results:
                if len(own) == 2:
                    break
                intent = row["intent"]
                if row["kind"] != kind or intent in own or (intent in used and not allow_repeat):
                    continue
                own.add(intent)
                examples.append(dict(row, repeated_intent=intent in used))
                used.add(intent)
        if len(own) != 2:
            raise ValueError(f"Insufficient distinct intents for {kind}")
    return examples, results, counts


def token_influence(kind, contributions, indices):
    """Resolve ties by earliest token position."""
    def priority(i):
        x = contributions[i]
        if kind == "harmful":
            return -x
        return x if kind == "beneficial" else abs(x)
    return max(indices, key=priority)


def compare_budgets(results, bootstrap):
    comparisons = {}
    for left, right in ((34, 64), (64, 128), (34, 128)):
        for method in results[left].keys() & results[right].keys():
            if method == "full":
                continue
            a, b = results[left][method], results[right][method]
            comparisons[f"{method}_{left}_minus_{right}"] = paired(np.asarray(a), b, bootstrap)
    return dict(sorted(comparisons.items()))
