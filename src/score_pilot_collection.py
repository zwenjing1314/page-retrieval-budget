"""Separate recorded-page ranks, paired margins and compression-induced reversals."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from .build_merge_blocks import setup
from .encode_economics import save
from .evaluation.ranking import rank
from .score_shared_candidates import check, scan
from .utils.files import digest, load


def positions(scores, positives):
    """One-based position with the original ascending page key as tie break."""
    target = scores[np.arange(len(scores)), positives, None]
    ahead = (scores > target) | ((scores == target) & (np.arange(scores.shape[1]) < positives[:, None]))
    return 1 + ahead.sum(1)


def gain(ranks):
    return np.where(ranks <= 5, 1 / np.log2(ranks + 1), 0.)


def compare_ranks(ranks, base, components, config):
    changes = gain(ranks) - gain(base)
    groups = np.unique(components)
    means = np.array([changes[components == k].mean() for k in groups])
    rng = np.random.default_rng(config["seeds"][0])
    samples = rng.choice(means, (config["bootstrap_draws"], len(means))).mean(1)
    return dict(questions=len(ranks), top1=int(sum(ranks == 1)), top5=int(sum(ranks <= 5)),
                ndcg5=float(gain(ranks).mean()), delta=float(changes.mean()),
                improved=int(sum(changes > 0)), worsened=int(sum(changes < 0)),
                enters=int(sum((ranks <= 5) & (base > 5))), exits=int(sum((ranks > 5) & (base <= 5))),
                components=len(means), macro_delta=float(means.mean()),
                positive_groups=int(sum(means > 1.e-12)), negative_groups=int(sum(means < -1.e-12)),
                macro_descriptive_interval=np.quantile(samples, [.025, .975]).tolist())


def pair_transition(full, ward, mask, tol):
    def sign(x):
        return "tie" if abs(x) <= tol else "ahead" if x > 0 else "behind"
    return dict(Counter(f"{sign(f)}_to_{sign(w)}" for f, w in zip(full[mask], ward[mask])))


def audit_scores(matrix, qs, gpu, ids, pos, neg):
    # Check every query against the entire index in double precision, including ties.
    error = 0.
    rank_changes = []
    for j, q in enumerate(qs):
        cpu = np.concatenate([(q @ block.astype(float).transpose(0, 2, 1)).max(2).sum(1)
                              for block in np.array_split(matrix, 16)])
        error = max(error, float(np.abs(cpu - gpu[j]).max()))
        a, b = rank(ids, cpu, len(ids)), rank(ids, gpu[j], len(ids))
        if not np.array_equal(a, b):
            rank_changes.append(j)
        np.testing.assert_array_equal(a[:5], b[:5])
        for i in (pos[j], neg[j]):
            assert np.flatnonzero(a == i)[0] == np.flatnonzero(b == i)[0]
    assert error < 2.e-5
    return dict(max_abs=error, differing_orders=rank_changes)


@torch.inference_mode()
def run(source, out):
    setup()
    study = load("configs/pilot_direction.json")
    meta = load(source/"summary.json")
    manifests = [source/"summary.json", source/"lock.json"] + [
        Path("runs")/f"pilot-{k}/summary.json" for k in ("directions", "contrast", "menu", "wording", "controls")]
    for f in manifests:
        check(load(f)["hashes"])
    rows = load("runs/pilot-contrast/relations.json")
    margins = load("runs/pilot-wording/margins.json")
    omissions = set(load("runs/pilot-reading/paired.json")["exclude_on_pair_review"])
    cards = np.array([r["card"] for r in rows])
    assert len(set(cards)) == len({r["query_id"] for r in rows}) == len(rows)
    with np.load("runs/pilot-directions/queries.npz") as z:
        assert list(cards) == z.files
        queries = [z[c].astype(float) for c in cards]
    inputs = [torch.from_numpy(q).float().cuda() for q in queries]
    ids = np.array(load(source/"ward128/ids.json"))
    indices = list(map(int, ids))
    assert indices == sorted(set(indices))
    pages = load("runs/pilot-pixels/pages.json")
    docs = np.array([pages[i]["doc"] for i in indices])
    pos, neg, target = [np.array([indices.index(r[k]) for r in rows]) for k in ("pos", "neg", "target")]
    assert np.all(docs[pos] == docs[neg])
    assert all(meta["targets"][r["image_ref"]] == r["target"] for r in rows)
    components = np.array([r["component"] for r in rows])
    assert len(set(components)) == len(set(docs)) == 30
    out.mkdir(parents=True, exist_ok=False)
    scores, pairs, ranks, errors = {}, {}, {}, {}
    qidx = np.arange(len(cards))
    same_doc = docs[None, :] == docs[pos, None]
    for name, stats in meta["methods"].items():
        assert list(ids) == load(source/name/"ids.json")
        assert sum(p.stat().st_size for p in (source/name).iterdir()) == stats["index_bytes"]
        matrix = np.fromfile(source/name/"pages.fp16", np.float16).reshape(len(ids), stats["capacity"], 128)
        values = scan(inputs, torch.from_numpy(matrix).cuda().float())
        errors[name] = audit_scores(matrix, queries, values, ids, pos, neg)
        scores[name] = values
        pairs[name] = values[qidx, pos] - values[qidx, neg]
        ranks[name] = positions(values, pos)
        ranks[name+"_local"] = positions(np.where(same_doc, values, -np.inf), pos)
        print(name, errors[name], flush=True)
    primary = np.zeros(len(rows), bool)
    for angle, report in margins.items():
        for group in report.values():
            for card, data in group["original"].items():
                i = list(cards).index(card)
                primary[i] = True
                assert abs(pairs["ward128"][i] - data["margin"][0]) < 2.e-5
    strict = primary & ~np.isin(cards, sorted(omissions))
    assert (primary.sum(), strict.sum()) == (27, 19)
    masks = dict(all=np.ones(len(rows), bool), screened=np.array([r["distance"] > study["phash_limit"] for r in rows]),
                 focal=primary, paired=strict)
    results = {}
    for group, selected in masks.items():
        subset = {}
        for name, values in ranks.items():
            base = ranks["ward128_local" if name.endswith("_local") else "ward128"]
            subset[name] = compare_ranks(values[selected], base[selected], components[selected], study)
        subset["pairs"] = pair_transition(pairs["full"], pairs["ward128"], selected, 2.e-5)
        results[group] = subset
        print(group, subset["pairs"], flush=True)
    records = []
    for j, r in enumerate(rows):
        records.append(dict(card=r["card"], page=r["image_ref"], rank={k: int(v[j]) for k, v in ranks.items()},
                            groups=[k for k, v in masks.items() if v[j]],
                            margins={k: float(v[j]) for k, v in pairs.items()}))
    save(out/"records.json", records)
    np.savez(out/"scores.npz", ids=ids, cards=cards, pos=pos, neg=neg, target=target, **scores)
    files = manifests + [Path(__file__), Path("src/scoring/maxsim.py"), Path("src/score_shared_candidates.py"),
                         out/"scores.npz", out/"records.json"]
    save(out/"summary.json", dict(command=sys.argv, relative_to="ward128", audit=errors, groups=results,
                                   hashes={str(f): digest(f) for f in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
