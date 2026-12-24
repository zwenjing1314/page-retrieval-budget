"""Outer bounds for any number of substitutions in the already frozen menus."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from .audit_pilot_capacity import rank_limits
from .build_merge_blocks import setup
from .encode_economics import save
from .score_pilot_collection import gain, positions
from .score_shared_candidates import check
from .utils.files import digest, load


def peak_bounds(sim, slots, alternatives):
    """Each token may independently choose the vector in every editable cluster."""
    lo, hi = sim.clone(), sim.clone()
    expanded = slots[None, :].expand(len(sim), -1)
    lo.scatter_reduce_(1, expanded, alternatives, reduce="amin", include_self=True)
    hi.scatter_reduce_(1, expanded, alternatives, reduce="amax", include_self=True)
    return torch.stack([lo.amax(1), sim.amax(1), hi.amax(1)], dim=1)


def summarize(bounds, data, padding):
    pos = data["pos"]
    full = positions(data["full"], pos)
    base = positions(data["ward128"], pos)
    np.testing.assert_allclose(bounds[:, :, 1], data["ward128"], atol=padding, rtol=0)
    np.testing.assert_array_equal(positions(bounds[:, :, 1], pos), base)
    assert np.all(bounds[:, :, 0] <= bounds[:, :, 1]) and np.all(bounds[:, :, 1] <= bounds[:, :, 2])
    best, worst = rank_limits(bounds + np.array([-padding, 0, padding]), pos)
    loss = gain(full) > gain(base)
    improve = gain(best) > gain(base)
    def cards(mask):
        return data["cards"][mask].tolist()
    return dict(losses=int(loss.sum()), could_improve=cards(improve), loss_might_improve=cards(improve & loss),
                loss_might_recover=cards(loss & (best <= full)), might_enter=cards((base > 5) & (best <= 5)),
                might_worsen=cards(gain(worst) < gain(base)), optimistic_delta=float((gain(best) - gain(base)).mean()))


@torch.inference_mode()
def run(source, ranks, capacity, out):
    setup()
    manifests = [d/"summary.json" for d in (source, ranks, capacity, Path("runs/pilot-directions"))]
    for f in manifests:
        check(load(f)["hashes"])
    with np.load(ranks/"scores.npz") as z:
        data = dict(z)
    with np.load(capacity/"options.npz") as z:
        slots, vectors = z["slots"], z["vectors"]
    with np.load("runs/pilot-directions/queries.npz") as z:
        qs = [z[k] for k in data["cards"]]
    ward = np.fromfile(source/"ward128/pages.fp16", np.float16).reshape(-1, 128, 128)
    assert len(ward) == len(slots) == len(data["ids"])
    assert list(data["ids"]) == load(source/"ward128/ids.json")
    assert all(sorted(np.unique(s, return_counts=True)[1]) == [2]*8 for row in slots for s in row)
    out.mkdir(parents=True, exist_ok=False)
    tokens = torch.from_numpy(np.concatenate(qs)).cuda().double()
    offsets = np.cumsum([0]+list(map(len, qs)))[:-1]
    tables = []
    # CPU scatter reduction keeps ties deterministic. Use FP64 for both dot products.
    for i, page in enumerate(ward):
        sim = (tokens @ torch.from_numpy(page).cuda().double().T).cpu()
        values = (tokens @ torch.from_numpy(vectors[i].reshape(-1, 128)).cuda().double().T).cpu()
        bounds = []
        for candidates in (np.arange(16), np.arange(16, 32), np.arange(32)):
            peaks = peak_bounds(sim, torch.from_numpy(slots[i].ravel()[candidates]).long(), values[:, candidates])
            bounds.append(np.add.reduceat(peaks.numpy(), offsets, axis=0))
        tables.append(np.stack(bounds))
    bounds = np.stack(tables, axis=2)
    names = [str(a) for a in load(source/"summary.json")["angles"]] + ["union"]
    padding = load("configs/shared_actions.json")["precision"]
    results = {}
    for i, name in enumerate(names):
        results[name] = summarize(bounds[i], data, padding)
        print(name, results[name]["loss_might_improve"], results[name]["might_enter"], flush=True)
        if name != "union":
            exact = load(capacity/"summary.json")["bounds"][name]["16"]
            assert set(exact["improvable"]) <= set(results[name]["could_improve"])
            assert set(exact["vulnerable"]) <= set(results[name]["might_worsen"])
        assert np.all(bounds[-1, :, :, 0] <= bounds[i, :, :, 0])
        assert np.all(bounds[-1, :, :, 2] >= bounds[i, :, :, 2])
    np.savez(out/"bounds.npz", cards=data["cards"], ids=data["ids"], bounds=bounds, names=names)
    manifests += [Path(__file__), Path("configs/shared_actions.json"), Path("src/audit_pilot_capacity.py"),
                  Path("src/score_pilot_collection.py"), out/"bounds.npz"]
    save(out/"summary.json", dict(command=sys.argv, diagnostic_only=True, padding=padding, results=results,
                                   hashes={str(f): digest(f) for f in manifests}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "ranks", "capacity", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.source, args.ranks, args.capacity, args.output)
