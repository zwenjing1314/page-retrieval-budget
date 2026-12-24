"""Bound rank changes in the existing action menus and test one ambiguous evidence pair."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from .build_merge_blocks import setup
from .build_shared_candidates import CAL, CONFIG, page_record, pack, questions
from .encode_economics import save
from .score_pilot_collection import gain, positions
from .score_shared_candidates import check
from .utils.files import digest, load


def rank_limits(scores, pos):
    """Scores [questions, pages, choices], including no edit. Relax sharing across questions."""
    lo, hi = scores.min(2), scores.max(2)
    ix = np.arange(len(pos)), pos
    best, worst = lo.copy(), hi.copy()
    best[ix], worst[ix] = hi[ix], lo[ix]
    return positions(best, pos), positions(worst, pos)


def uniform_gain(table, pos):
    """Expected single-positive nDCG@5 when each page independently draws a fixed action."""
    n, k = table.shape
    # Condition on the labeled page. Tied scores favor earlier IDs.
    ids = np.arange(n)
    score = table[pos]
    ahead = (table[None] > score[:, None, None]) | (
        (table[None] == score[:, None, None]) & (ids[None, :, None] < pos))
    prob = ahead.mean(2)
    prob[:, pos] = 0.
    sure = (prob == 1).sum(1)
    if sure.min() >= 5:
        return 0.
    varying = np.where(prob < 1., prob, 0.)
    mass = np.zeros((k, 5))
    mass[:, 0] = 1.
    for col in varying[:, varying.any(0)].T:
        mass = mass * (1 - col[:, None]) + np.pad(mass[:, :-1], ((0, 0), (1, 0))) * col[:, None]
    return float((mass * gain(1 + sure[:, None] + np.arange(5))).sum(1).mean())


def extra_evidence(values, positive, other):
    order = np.argsort(-values, kind="stable")
    r, s = [int(np.flatnonzero(order == i)[0]) + 1 for i in (positive, other)]
    dcg = gain(np.array([r, s])).sum()
    return float(dcg / gain(np.array([1, 2])).sum())


def stress_test(data, omitted, alternate):
    j = list(data["cards"]).index(omitted)
    i = list(data["ids"].astype(int)).index(alternate)
    pos = data["pos"]
    assert i == data["neg"][j] and pos[j] != i
    results = {}
    for key in ("ward128", "full", "span_0", "span_1"):
        values = data[key]
        g = gain(positions(values, pos))
        other = extra_evidence(values[j], pos[j], i)
        results[key] = dict(original=float(g.mean()), without_card=float(np.delete(g, j).mean()),
                            two_relevant=float((g.sum() - g[j] + other)/len(g)), card_gain=other)
    return results


def menu_for_page(record, angle, policy):
    selected = record["menus"][angle][policy] - 1
    fixed = record["choices"][f"{policy}_{angle}"] - 1
    assert fixed >= 0 and fixed in selected and len(set(selected)) == 16
    others = [v for v in selected if v != fixed and record["slots"][v] == record["slots"][fixed]]
    assert len(others) == 1
    return [fixed, *others] + [k for k in selected if k != fixed and k not in others]


def score_options(queries, ward, slots, new):
    """Exact external peak for one replacement. Use the already rounded FP16 coordinates."""
    sim = queries @ ward.T
    peaks, winners = sim.topk(2, dim=-1)
    outside = torch.where(winners[:, :1] == slots[None, :], peaks[:, 1:], peaks[:, :1])
    return torch.cat([peaks[:, :1], torch.maximum(outside, queries @ new.T)], 1)


@torch.inference_mode()
def run(source, ranks, out):
    setup()
    manifests = [source/"summary.json", source/"lock.json", ranks/"summary.json",
                 Path("runs/pilot-directions/summary.json"), Path("runs/pilot-directions/lock.json"),
                 Path("runs/pilot-menu/summary.json"), Path("runs/pilot-contrast/summary.json")]
    for path in manifests:
        check(load(path)["hashes"])
    shared = load(CONFIG)
    study = load("configs/pilot_direction.json")
    with np.load(ranks/"scores.npz") as z:
        data = dict(z)
    assert list(data["ids"]) == load(source/"ward128/ids.json")
    features = torch.from_numpy(np.load(source/"features.npy")).cuda()
    ward = torch.from_numpy(np.fromfile(source/"ward128/pages.fp16", np.float16).reshape(-1, 128, 128)).cuda().float()
    tokens, weights = pack(questions(CAL/"calibration.npz"))
    out.mkdir(parents=True, exist_ok=False)
    # Select only from the existing slots and members, before loading any evaluation embeddings.
    banks = []
    for i, page in enumerate(features):
        rec = page_record(page, ward[i], shared, i, tokens, weights, np.zeros(5))
        picks = [menu_for_page(rec, a, study["policy"]) for a in range(2)]
        banks.append((rec["slots"][picks], np.stack([rec["vectors"][a, p] for a, p in enumerate(picks)]),
                      rec["members"][picks]))
    slots, vectors, members = map(np.stack, zip(*banks))
    np.testing.assert_array_equal(members[:, :, 0].T + 1, load(source/"actions.json"))
    np.savez(out/"options.npz", slots=slots, vectors=vectors, members=members)
    print("Reconstructed fixed menus", flush=True)
    with np.load("runs/pilot-directions/queries.npz") as z:
        qs = [z[k].astype(float) for k in data["cards"]]
    query = torch.from_numpy(np.concatenate(qs)).cuda()
    offsets = np.cumsum([0]+list(map(len, qs)))[:-1]
    per_page = []
    for i, matrix in enumerate(ward):
        values = score_options(query, matrix.double(), torch.from_numpy(slots[i].ravel()).cuda(),
                               torch.from_numpy(vectors[i].reshape(-1, 128)).cuda().double())
        per_page.append(np.add.reduceat(values.cpu().numpy(), offsets, axis=0))
    cube = np.stack(per_page, axis=1)
    np.testing.assert_allclose(cube[:, :, 0], data["ward128"], rtol=0, atol=2.e-5)
    pos = data["pos"]
    base = positions(cube[:, :, 0], pos)
    full = positions(data["full"], pos)
    prior = load("runs/pilot-menu/responses.json")
    records = load(ranks/"records.json")
    results = {}
    tables = {}
    for ai, angle in enumerate(shared["angles"]):
        label = str(angle)
        table = cube[:, :, [0] + list(range(1 + 16*ai, 17 + 16*ai))]
        np.testing.assert_allclose(table[:, :, 1], data[f"span_{ai}"], rtol=0, atol=2.e-5)
        original = {v["id"]: v for v in prior[label]}
        for j, row in enumerate(records):
            i = data["target"][j]
            menu = original[row["page"]]
            match = [menu["members"].index(m) for m in members[i, ai]]
            delta = np.array(menu["responses"][row["card"]])[match]
            np.testing.assert_allclose((table[j, i, 1:] - table[j, i, 0])/len(qs[j]), delta, rtol=0, atol=1.e-12)
        results[label] = {}
        for size in (2, 16):
            options = table[:, :, :size+1]
            best, worst = rank_limits(options, pos)
            assert np.all(best <= base) and np.all(worst >= base)
            random = np.array([uniform_gain(v[:, 1:], p) for v, p in zip(options, pos)])
            up, down = gain(best) > gain(base), gain(worst) < gain(base)
            bad = gain(full) > gain(base)
            def cards(mask):
                return data["cards"][mask].tolist()
            summary = dict(improvable=cards(up), vulnerable=cards(down),
                           compression_losses=cards(bad), losses_can_improve=cards(bad & up),
                           losses_can_restore=cards(bad & (best <= full)), can_reenter=cards((base > 5) & (best <= 5)),
                           optimistic_delta=float((gain(best)-gain(base)).mean()),
                           pessimistic_delta=float((gain(worst)-gain(base)).mean()),
                           uniform_forced_delta=float((random-gain(base)).mean()))
            results[label][str(size)] = summary
            tables[f"option_{ai}_{size}"] = np.stack([best, worst, random])
            print(angle, size, len(cards(up)), len(cards(bad & up)), summary["uniform_forced_delta"], flush=True)
    np.savez(out/"limits.npz", cards=data["cards"], **tables)
    stress = stress_test(data, "item_0119", 125)
    print("Sensitivity", stress, flush=True)
    manifests += [Path(__file__), out/"options.npz", out/"limits.npz", Path("src/score_pilot_collection.py"),
                  Path("runs/pilot-checks/check_000.png"), Path("runs/mmdocir-image-intake/blind/page_016.png")]
    save(out/"summary.json", dict(command=sys.argv, bounds=results, contact_sensitivity=stress,
                                   hashes={str(f): digest(f) for f in manifests}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "ranks", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.source, args.ranks, args.output)
