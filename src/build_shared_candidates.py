"""Freeze geometric proposals and calibration-only choices before loading target queries."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
import torch

from .build_angular_probes import response, write
from .build_merge_blocks import setup
from .compression.merge_blocks import partition
from .compression.ward_edits import cluster_means, unit
from .diagnose_edits import ROOT, CAL, questions, pack, read_index
from .encode_economics import save, sync_clock
from .utils.files import digest, load

CONFIG = Path("configs/shared_actions.json")
FOLDERS = {"economics": ROOT/"economics-fixed-128", "shift": ROOT/"shift-retrieval"}


def record(out, files):
    save(out, dict(command=sys.argv, python=sys.version, scipy=scipy.__version__, torch=torch.__version__,
                   numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   limit=load(CONFIG)["time_limit_seconds"],
                   env={k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "OPENBLAS_NUM_THREADS",
                       "OMP_NUM_THREADS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTHONHASHSEED")},
                   hashes={str(p): digest(p) for p in files}))


def greedy_order(ids, x, cosine, limit):
    # IDs already sorted. Break exact ties by ascending member ID.
    ids = np.asarray(ids)
    chosen = [ids[cosine[ids].argmin()]]
    left = ids[ids != chosen[0]]
    while len(chosen) < limit:
        j = (x[left] @ x[chosen].T).max(axis=1).argmin()
        chosen.append(left[j])
        left = np.delete(left, j)
    return chosen


def geometry(raw, ward, cfg):
    x = unit(raw)
    arr = x.cpu().double().numpy()
    labels, _ = partition(arr, len(ward))
    assert torch.equal(cluster_means(x, labels, len(ward)), ward)
    center = np.zeros((len(ward), arr.shape[1]))
    np.add.at(center, labels, arr)
    center /= np.bincount(labels)[:, None]
    norms = np.linalg.norm(center, axis=1)
    assert norms.min() > 0
    center /= norms[:, None]
    cos = (arr * center[labels]).sum(1)
    tangents = arr - cos[:, None] * center[labels]
    lengths = np.linalg.norm(tangents, axis=1)
    legal = np.where((cos < np.cos(max(cfg["angles"]))) & (lengths > 1e-10))[0]
    tangents[legal] /= lengths[legal, None]
    vectors = np.stack([(np.cos(a) * center[labels] + np.sin(a) * tangents).astype(np.float16)
                        for a in cfg["angles"]])
    vectors[vectors == 0] = 0
    old = ward.cpu().numpy().astype(np.float16)
    # Exclude actual FP16 duplicates for either angle, including signed zeros.
    seen = [set() for _ in vectors]
    by_slot = [[] for _ in center]
    for i in legal:
        j = labels[i]
        keys = [(j, v[i].tobytes()) for v in vectors]
        if any(k in pool for k, pool in zip(keys, seen)) or np.any(np.all(vectors[:, i] == old[j], axis=1)):
            continue
        for k, pool in zip(keys, seen):
            pool.add(k)
        by_slot[j].append(i)
    ordered = np.argsort(norms, kind="stable")
    pool = [j for j in ordered if len(by_slot[j]) >= cfg["min_directions"]]
    old_pool = [j for j in ordered if len(by_slot[j]) >= 2][:8]
    original = [i for j in old_pool for i in greedy_order(by_slot[j], arr, cos, 2)]
    assert len(original) == 16
    eligible = np.asarray(pool, dtype=int)
    layout = np.array([greedy_order(by_slot[j], arr, cos, 4) for j in pool], dtype=int).reshape(-1, 4)
    natural = {k: sum(len(b) >= d for b in by_slot) >= c for k, (c, d) in cfg["layouts"].items()}
    return labels, center, vectors, tangents, eligible, layout, original, natural


def span_scores(tokens, weights, center, angles):
    # Exact unquantized normalized centers, with every other cluster as competition.
    t = tokens.double()
    h = t @ torch.as_tensor(center, device=t.device).T
    top, ix = h.topk(2, dim=1)
    outside = top[:, :1].expand_as(h).clone()
    outside.scatter_(1, ix[:, :1], top[:, 1:])
    orthogonal = (t.square().sum(1, keepdim=True) - h.square()).clamp_min(0).sqrt()
    result = []
    for a in angles:
        mid, reach = h * np.cos(a), orthogonal * np.sin(a)
        width = torch.maximum(outside, mid + reach) - torch.maximum(outside, mid - reach)
        result.append((weights @ width).cpu().numpy())
    return result


def proposals(cfg, page, eligible, layout, original, span):
    ok = len(eligible) >= cfg["min_clusters"]
    if not ok:
        layout = np.zeros((16, 4), dtype=int)
    choices = {k: layout[:c, :d].ravel() for k, (c, d) in cfg["layouts"].items()}
    best = np.argsort(-span[eligible], kind="stable")[:8] if ok else np.arange(8)
    choices["span"] = layout[best, :2].ravel()
    for seed in cfg["seeds"]:
        gen = np.random.default_rng([seed, page, 0])
        blocks = np.array_split(np.arange(len(layout)), cfg["strata"])
        selected = np.concatenate([gen.choice(b, int((b < 8).sum()), replace=False) for b in blocks])
        choices[f"slots_{seed}"] = layout[selected, :2].ravel()
        gen = np.random.default_rng([seed, page, 1])
        cols = np.argsort(gen.random((8, 4)), axis=1)[:, :2]
        choices[f"members_{seed}"] = np.take_along_axis(layout[:8], cols, axis=1).ravel()
    if not ok:
        choices = {k: np.full(len(v), -1) for k, v in choices.items()}
    choices["original"] = np.array(original)
    return choices


def page_record(raw, ward, cfg, page, tokens, weights, timings):
    t = sync_clock()
    labels, center, vectors, tangent, eligible, layout, original, natural = geometry(raw, ward, cfg)
    t2 = sync_clock()
    spans = span_scores(tokens, weights, center, cfg["angles"])
    t3 = sync_clock()
    menus = [proposals(cfg, page, eligible, layout, original, s) for s in spans]
    members = np.unique(np.concatenate([ids for menu in menus for ids in menu.values()]))
    members = members[members >= 0]
    # Index 0 represents no change. All menus address the same per-page member table.
    ordered = members[np.lexsort((members, labels[members]))]
    convert = np.zeros(len(labels)+1, dtype=int)
    convert[ordered] = np.arange(len(ordered))+1
    slots = labels[ordered]
    test_vectors = vectors[:, ordered]
    t4 = sync_clock()
    _, changes = response(tokens, ward, np.tile(slots, len(menus)), test_vectors.reshape(-1, 128))
    scores = (weights @ changes.double().abs()).cpu().numpy().reshape(len(menus), -1)
    t5 = sync_clock()
    decisions = {}
    packed = []
    for ai, menu in enumerate(menus):
        probe = menu["expanded"].reshape(8, 4)
        importance = np.r_[0., scores[ai]]
        chosen = np.argsort(-importance[convert[probe]], axis=1, kind="stable")[:, :2]
        menu["calibrated_members"] = np.take_along_axis(probe, chosen, axis=1).ravel()
        packed.append({k: convert[v] for k, v in menu.items()})
        for name in cfg["deploy"]:
            ids = np.sort(convert[menu[name]])
            best = ids[importance[ids].argmax()]
            best = int(best) if importance[best] > 0 else 0
            code = f"{name}_{ai}"
            decisions[code] = best
            if name in cfg["matched_random"]:
                for seed in cfg["seeds"]:
                    rng = np.random.default_rng([seed, page, 2])
                    decisions[f"{code}_random_{seed}"] = int(rng.choice(ids)) if best else 0
    timings += np.array([t2-t, t3-t2, t4-t3, t5-t4, perf_counter()-t5])
    return dict(slots=slots, vectors=test_vectors, members=ordered, choices=decisions,
                tangent=tangent[ordered], menus=packed, natural=natural, eligible=len(eligible),
                importance=scores)


def build(name, out, cfg, tokens, weights):
    start = sync_clock()
    cache, fixed = ROOT / (name+"-embeddings"), FOLDERS[name]
    for f in ["pages.npy", "ids.json"]:
        assert digest(cache/f) == load(cache/"encoding.json")["sha256"][f]
    ids = load(cache/"ids.json")
    assert ids == list(range(len(ids)))
    report = load(fixed/"summary.json")["methods"]["ward128"]
    ward = read_index(fixed, "ward128", ids, cfg["capacity"], report)
    pages = torch.from_numpy(np.load(cache/"pages.npy")).cuda()
    batch, timings = [], np.zeros(5)
    for i, raw in enumerate(pages):
        batch.append(page_record(raw, ward[i], cfg, i, tokens, weights, timings))
        if i % 200 == 0:
            print(name, i, batch[-1]["eligible"], flush=True)
    n = len(batch)
    width = max(len(b["slots"]) for b in batch)
    table = {}
    for key, dtype, fill in [("members", np.int16, -1), ("slots", np.int16, 0),
                             ("tangent", np.float32, 0), ("vectors", np.float16, 0),
                             ("importance", np.float64, 0)]:
        values = []
        for b in batch:
            v = b[key]
            pad = [(0, 0)] * v.ndim
            pad[int(key in ("vectors", "importance"))] = (0, width-len(b["slots"]))
            values.append(np.pad(v.astype(dtype), pad, constant_values=fill))
        table[key] = np.stack(values)
    table["eligible"] = np.array([b["eligible"] for b in batch])
    schemes = list(batch[0]["menus"][0])
    for k in schemes:
        table["menu_"+k] = np.stack([[m[k] for m in b["menus"]] for b in batch])
    for k in batch[0]["choices"]:
        table["decision_"+k] = np.array([b["choices"][k] for b in batch])
    real = ward.cpu().numpy().astype(np.float16)
    np.savez(out/"table.npz", **table)
    policies = {}
    slot_ids = table["slots"].astype(int)
    index_time = sync_clock()
    for k in batch[0]["choices"]:
        a = int(k.split("_")[1])
        policies[k] = write(out/k, fixed/"ward128", real, slot_ids, table["vectors"][:, a],
                            table["decision_"+k])
    end = sync_clock()
    stats = dict(eligible=int((table["eligible"] >= cfg["min_clusters"]).sum()),
                 distribution=np.percentile(table["eligible"], [0, 25, 50, 75, 100]).tolist(),
                 natural={k:sum(int(b["natural"][k]) for b in batch) for k in cfg["layouts"]},
                 pages=n, max_candidates=width, schemes=schemes, policies=policies,
                 timings=dict(zip(["geometry", "span", "menus", "reference", "choices"], timings.tolist())),
                 peak_allocated=torch.cuda.max_memory_allocated(),
                 seconds=end-start, write_indexes=end-index_time, table=digest(out/"table.npz"))
    save(out/"manifest.json", stats)
    print(name, stats["eligible"], stats["distribution"], stats["timings"], flush=True)


@torch.inference_mode()
def main(out):
    setup()
    out.mkdir(parents=True, exist_ok=False)
    cfg = load(CONFIG)
    assert cfg["min_directions"] == 4 and cfg["min_clusters"] == 16
    assert cfg["capacity"] == 128 and cfg["angles"] == [0.16, 0.08]
    inputs = [CONFIG, Path(__file__), CAL/"encoding.json", CAL/"calibration.npz",
              Path("src/build_angular_probes.py"), Path("src/compression/merge_blocks.py"),
              Path("src/compression/ward_edits.py"), Path("src/diagnose_edits.py")]
    for source in cfg["sources"]:
        base, cache = FOLDERS[source], ROOT/(source+"-embeddings")
        inputs += [cache/"pages.npy", cache/"ids.json", cache/"encoding.json", base/"summary.json"]
        inputs += [base/"ward128"/f for f in ("pages.fp16", "layout.json", "ids.json")]
    record(out/"lock.json", inputs)
    assert digest(CAL/"calibration.npz") == load(CAL/"encoding.json")["sha256"]
    reference = questions(CAL/"calibration.npz")
    tokens, weights = pack(reference)
    assert len(reference) == 28 and len(tokens) == 793
    for name in cfg["sources"]:
        (out/name).mkdir()
        build(name, out/name, cfg, tokens, weights)
    save(out/"sealed.json", {str(p): digest(p) for p in
         [out/"lock.json"]+[out/k/"manifest.json" for k in cfg["sources"]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
