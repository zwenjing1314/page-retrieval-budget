"""Trace annotated-page rank changes to the edited page or the competing pages."""
import argparse
from pathlib import Path
import sys

import numpy as np

from .encode_economics import save
from .score_pilot_collection import gain, positions
from .score_shared_candidates import check
from .utils.files import digest, load


def decompose(before, after, pos):
    """Swap the labeled page and all others in both orders. Results are diagnostic only."""
    ix = np.arange(len(pos)), pos
    own = before.copy()
    own[ix] = after[ix]
    others = after.copy()
    others[ix] = before[ix]
    ranks = np.stack([positions(m, pos) for m in (before, own, others, after)])
    a, b, c, d = gain(ranks)
    page = (b - a + d - c) / 2
    rest = (c - a + d - b) / 2
    np.testing.assert_allclose(page + rest, d - a, atol=1.e-14)
    return ranks, page, rest


def target_ranks(scores, positive, target, changes):
    """Exhaustively rescore one target while keeping every other page fixed."""
    indices = np.arange(len(scores))
    values = scores[target] + changes
    if positive == target:
        higher = scores[None, :] > values[:, None]
        equal = scores[None, :] == values[:, None]
        ahead = higher | (equal & (indices < positive))
        ahead[:, positive] = False
        return 1 + ahead.sum(1)
    other = (scores > scores[positive]) | ((scores == scores[positive]) & (indices < positive))
    other[target] = False
    outrank = (values > scores[positive]) | ((values == scores[positive]) & (target < positive))
    return 1 + other.sum() + outrank.astype(int)


def summarize(table, rows, focus):
    pages = sorted({r["image_ref"] for r, use in zip(rows, focus) if use})
    by_page = np.stack([table[[use and row["image_ref"] == alias for row, use in zip(rows, focus)]].sum(0)
                        for alias in pages])
    assert (table[:, 0] == 0).all()
    return dict(questions=int(focus.sum()), pages=len(pages),
                improvable=int((table[focus].max(1) > 0).sum()),
                vulnerable=int((table[focus].min(1) < 0).sum()),
                per_question=float(table[focus].max(1).mean()),
                shared=float(by_page.max(1).sum()/focus.sum()),
                pages_with_opportunity=int((by_page.max(1) > 1.e-12).sum()))


def run(source, out):
    assert __debug__
    paths = [source/"summary.json", Path("runs/pilot-menu/summary.json"), Path("runs/pilot-contrast/summary.json"),
             Path("runs/pilot-wording/summary.json"), Path("runs/pilot-pixels/summary.json")]
    for f in paths:
        check(load(f)["hashes"])
    out.mkdir(parents=True, exist_ok=False)
    rows = load("runs/pilot-contrast/relations.json")
    records = load(source/"records.json")
    menus = load("runs/pilot-menu/responses.json")
    wording = load("runs/pilot-wording/summary.json")
    pages = load("runs/pilot-pixels/pages.json")
    alerts = load("runs/pilot-pixels/other.json")
    neighbors = load("runs/pilot-pixels/neighbors.json")
    hits = {pages[i]["doc"] for src in alerts.values() for i, *_ in src}
    cross = {pages[i]["doc"] for a, b, *_ in neighbors for i in (a, b) if pages[a]["doc"] != pages[b]["doc"]}
    with np.load(source/"scores.npz") as z:
        data = dict(z)
    pos, target, ids = data["pos"], data["target"], data["ids"].astype(int)
    ward = data["ward128"]
    assert [r["card"] for r in rows] == list(data["cards"]) == [r["card"] for r in records]
    groups = {k: np.array([k in r["groups"] for r in records]) for k in ("all", "screened", "focal", "paired")}
    groups["no_alert_doc"] = np.array([pages[r["target"]]["doc"] not in hits | cross for r in rows])
    summary, cases = {}, {}
    for source_name, dest_name in [("full", "ward128"), ("ward128", "span_0"), ("ward128", "span_1")]:
        before, after = data[source_name], data[dest_name]
        ranks, page, rest = decompose(before, after, pos)
        info = {}
        for group, use in groups.items():
            diff = gain(ranks[3]) - gain(ranks[0])
            info[group] = dict(n=int(use.sum()), pages=len(set(target[use])), annotated=float(page[use].mean()),
                               others=float(rest[use].mean()), change=float(diff[use].mean()),
                               changed=int(sum(diff[use] != 0)), exits=int(sum((ranks[0, use] <= 5) & (ranks[3, use] > 5))))
        summary[dest_name] = info
        cases[dest_name] = []
        for j in np.flatnonzero(gain(ranks[0]) != gain(ranks[3])):
            ranked = [np.argsort(-a[j], kind="stable")[:5] for a in [before, after]]
            cases[dest_name].append(dict(card=rows[j]["card"], alias=rows[j]["image_ref"], positive=int(ids[pos[j]]),
                                         ranks=ranks[:, j].tolist(), top5=[ids[k].tolist() for k in ranked]))
        print(dest_name, info["all"], info["no_alert_doc"], flush=True)
    oracle, details = {}, {}
    for angle, menu in menus.items():
        lookup = {p["id"]: p for p in menu}
        local = []
        pair = []
        case_ranks = {}
        for j, r in enumerate(rows):
            entry = lookup[r["image_ref"]]
            delta = np.r_[0., entry["responses"][r["card"]]] * r["length"]
            ranks = target_ranks(ward[j], pos[j], target[j], delta)
            assert ranks[0] == records[j]["rank"]["ward128"]
            # The FP32 reference must also be unambiguous for any nonzero counterfactual change.
            rival = np.delete(ward[j], pos[j]) if pos[j] == target[j] else ward[j, [pos[j]]]
            steps = ward[j, target[j]] + delta[delta != 0]
            if len(steps):
                assert np.min(np.abs(steps[:, None] - rival)) > 2.e-5
            case_ranks[r["card"]] = ranks.tolist()
            change = gain(ranks) - gain(ranks[0])
            local.append(change)
            pair.append(change[[0] + [i+1 for i in entry["selected"]]])
        oracle[angle] = {name: {k: summarize(np.array(v), rows, mask) for k, mask in groups.items()}
                         for name, v in [("two", pair), ("sixteen", local)]}
        details[angle] = case_ranks
        # Repeated half-splits are not distinct cards.
        flips = {c for p in wording["angles"][angle].values() for c, _ in p["original"]["changed"]}
        oracle[angle]["unique_pair_flips"] = sorted(flips)
        print(angle, oracle[angle]["sixteen"]["all"], oracle[angle]["sixteen"]["focal"], flush=True)
    save(out/"cases.json", cases)
    save(out/"target_ranks.json", details)
    paths += [Path(__file__), Path("src/score_pilot_collection.py"), out/"cases.json", out/"target_ranks.json"]
    save(out/"summary.json", dict(command=sys.argv, attribution=summary, diagnostic_only=oracle,
                                   hashes={str(f): digest(f) for f in paths}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
