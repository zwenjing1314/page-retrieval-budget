"""Replay frozen ranks and tabulate scores for feasible fixed-capacity states."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

from .analyze_capacity import query_pieces
from .audit_edits import replay
from .build_merge_blocks import setup, peaks, CONFIG, FIXED
from .dataset.economics import read_manifest
from .diagnose_edits import CACHE, ROOT, questions, read_index
from .encode_economics import save
from .scoring import maxsim
from .utils.files import check_snapshot, load, digest


def metadata(ids, out):
    cfg = load("configs/verification.json")
    data = Path(cfg["economics"])
    assert check_snapshot(data) == load(CACHE/"encoding.json")["snapshots"]["economics"]
    corpus, pages, langs, groups, _ = read_manifest(dict(load(cfg["reference_inputs"]), economics=data))
    assert ids == pages
    labels = defaultdict(set)
    file, = (data/"qrels").glob("*.parquet")
    for row in pq.read_table(file,columns=["query-id","corpus-id","score"]).to_pylist():
        assert row["score"] == 2
        labels[str(row["query-id"])].add(row["corpus-id"])
    file, = (data/"queries").glob("*.parquet")
    texts = {str(r["query-id"]): r["query"] for r in
             pq.read_table(file, columns=["query-id","query"]).to_pylist()}
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPaliProcessor
    init = load(cfg["model_initialization_from"])["initialization"]
    proc = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    body = {}
    for q, text in texts.items():
        tokens, positions = query_pieces(proc, text)
        body[q] = dict(length=len(tokens), body=positions)
    intent = {str(q):i for i,g in enumerate(groups) for q in g["query_ids"].values()}
    docs = {r["corpus-id"]:r["doc-id"] for r in corpus}
    save(out/"metadata.json", dict(ids=ids, docs=[docs[i] for i in ids], language=langs,
                                   intent=intent, tokens=body, labels={q:sorted(v) for q,v in labels.items()}))
    return labels, body


def cluster_max(dots, groups, count):
    # Column groups are sorted once, then reduced in fixed order.
    order = np.argsort(groups, kind="stable")
    cuts = np.r_[0, np.cumsum(np.bincount(groups, minlength=count))[:-1]]
    assert len(cuts) == count and np.diff(cuts).min() > 0
    return np.maximum.reduceat(dots[:, order], cuts, axis=1)


def token_stats(full, ward, labels):
    f = cluster_max(full, labels, ward.shape[1])
    first = np.sort(f, axis=1)[:, -3:][:, ::-1]
    w = ward.max(1)
    assert np.array_equal(first[:, 0], full.max(1))
    return np.column_stack([first, w])


def local_values(full, ward, extra, slots, changed):
    m = len(slots)//2
    outside = np.delete(ward, slots, axis=1).max(1)
    a = ward[:, slots].reshape(len(ward), m, 2).max(2)
    b = extra.reshape(len(ward), m, 2).max(2)
    cap = cluster_max(full, changed, ward.shape[1])[:, slots]
    r = np.minimum(extra, cap).reshape(len(ward), m, 2).max(2)
    return np.column_stack([outside, a, b, r])


@torch.inference_mode()
def run(source, out):
    setup()
    out.mkdir(parents=True, exist_ok=False)
    built = load(source/"built.json")
    assert all(digest(Path(p)) == h for p,h in built["inputs"].items())
    cfg = load(CONFIG)
    assert all(digest(CACHE/n) == h for n,h in load(CACHE/"encoding.json")["sha256"].items())
    ids = load(CACHE/"ids.json")
    labels, body = metadata(ids, out)
    queries = questions(CACHE/"queries.npz")
    keys = list(queries)
    assert all(len(t) == body[q]["length"] for q,t in queries.items())
    ref = load(FIXED/"summary.json")["methods"]
    banks, scores = {}, {}
    for name, k in [("full",1024),("ward128",128)]:
        _, table = replay(FIXED, name, ref[name], ids, queries, labels, k)
        banks[name] = read_index(FIXED, name, ids, k, ref[name])
        scores[name] = np.array([[table[q][i] for i in ids] for q in keys])
    print("Both frozen runs reproduced",flush=True)
    order = np.argsort(-scores["full"], kind="stable", axis=1)[:, :10]
    offsets = np.r_[0, np.cumsum([len(q) for q in queries.values()])]
    tokens = torch.cat(list(queries.values()))
    positions = np.zeros(len(tokens), dtype=np.int64)
    starts = np.r_[0, np.cumsum(np.diff(offsets)*10)]
    for i in range(len(keys)):
        positions[offsets[i]:offsets[i+1]] = starts[i] + np.arange(offsets[i+1]-offsets[i])
    rows = np.repeat(np.arange(len(keys)), np.diff(offsets))
    width = np.diff(offsets).max()
    token_pos = rows*width + np.arange(len(tokens))-offsets[rows]
    vector_pos = torch.as_tensor(token_pos,device="cuda")
    m = cfg["blocks"]
    states = 1 << m
    assert digest(source/"original.npy") == built["assignment_sha256"]
    original = np.load(source/"original.npy")
    choices, local, results = {}, {}, {}
    for name in cfg["profiles"]:
        path = source/name/"choices.npz"
        assert digest(path) == built["profiles"][name]["choices_sha256"]
        choices[name] = dict(np.load(path))
        local[name] = np.full((starts[-1], 1+3*m), np.nan, np.float32)
        results[name] = np.empty((len(ids),states,len(keys)), dtype=np.float64)
    details = np.full((starts[-1], 4), np.nan, np.float32)
    for p in range(len(ids)):
        qi, rank = np.where(order == p)
        pick = np.flatnonzero(np.isin(rows, qi))
        scale = np.zeros(len(keys), dtype=np.int64)
        scale[qi] = rank * np.diff(offsets)[qi]
        dest = positions[pick] + scale[rows[pick]]
        ward = tokens @ banks["ward128"][p].T
        relevant = tokens[pick]
        full_np = (relevant @ banks["full"][p].T).cpu().numpy()
        base_np = ward[pick].cpu().numpy()
        if len(pick):
            details[dest] = token_stats(full_np, base_np, original[p])
        for name, info in choices.items():
            slots = info["slots"][p]
            extra = tokens @ torch.from_numpy(info["extra"][p]).cuda().float().T
            h = peaks(ward, slots, extra)
            assert torch.equal(h[0], ward.amax(1))
            padded = h.new_zeros((states, len(keys)*width),dtype=torch.float64)
            padded[:,vector_pos] = h.double()
            results[name][p] = padded.view(states,len(keys),width).sum(-1).cpu().numpy()
            if len(pick):
                local[name][dest] = local_values(full_np, base_np, extra[pick].cpu().numpy(),
                                                slots, info["changed"][p])
        if (p+1) % 100 == 0:
            print("Scored",p+1,flush=True)
    assert np.isfinite(details).all()
    np.savez(out/"reference.npz", keys=keys, order=order, starts=starts, details=details, **scores)
    stats = {}
    for name in cfg["profiles"]:
        raw = results[name]
        assert np.isfinite(raw).all() and np.isfinite(local[name]).all()
        error = float(np.max(np.abs(raw[:,0].T-scores["ward128"])))
        assert error < cfg["margin_tolerance"]
        # Preserve the exact frozen score when a state changes no winning response.
        values = raw - raw[:, :1] + scores["ward128"].T[:, None]
        np.savez(out/(name+".npz"), values=values, local=local[name])
        checks = {}
        for key, meta in built["profiles"][name]["indices"].items():
            folder = source/name/key
            assert digest(folder/"pages.fp16") == meta["sha256"]
            vectors = torch.from_numpy(np.fromfile(folder/"pages.fp16",np.float16).reshape(len(ids),128,128)).cuda().float()
            masks = (choices[name]["calibration"] if key == "calibration" else
                     np.full(len(ids),["original","first","second","both"].index(key)))
            replayed = np.stack([maxsim(q,vectors).cpu().numpy() for q in queries.values()])
            predicted = values[np.arange(len(ids)), masks].T
            discrepancy = float(np.abs(replayed-predicted).max())
            assert discrepancy < cfg["margin_tolerance"]
            mismatch = int(np.any(np.argsort(-replayed,kind="stable")[:,:5] !=
                                  np.argsort(-predicted,kind="stable")[:,:5],axis=1).sum())
            checks[key] = dict(max_error=discrepancy,top5_mismatch=mismatch)
            np.save(out/(name+"_"+key+".npy"),replayed)
        stats[name] = dict(base_error=error, checks=checks)
    files = [Path(__file__), CONFIG, source/"built.json", CACHE/"encoding.json", ROOT/"reference-audit/protocol.json"]
    save(out/"scored.json",dict(inputs={str(p):digest(p) for p in files},stats=stats,
                                outputs={p.name:digest(p) for p in out.iterdir()},
                                peak=torch.cuda.max_memory_allocated()))
    print(stats,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
