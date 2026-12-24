"""Replay sealed FP16 indexes. Save all single-slot responses separately for diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .build_angular_probes import response
from .build_shared_candidates import CONFIG, FOLDERS, record
from .build_merge_blocks import setup
from .diagnose_edits import ROOT, questions, read_index
from .encode_economics import save, sync_clock
from .scoring import maxsim
from .utils.files import load, digest


def check(hashes):
    for key, value in hashes.items():
        if digest(Path(key)) != value:
            raise RuntimeError(f"Changed input: {key}")


def scan(qs, pages):
    return torch.stack([maxsim(q, pages) for q in qs]).cpu().numpy().astype(float)


def replay(cfg, name, src, out):
    cache = ROOT/(name+"-embeddings")
    summary = load(src/"manifest.json")
    assert digest(src/"table.npz") == summary["table"]
    with np.load(src/"table.npz") as z:
        table = dict(z)
    ids = load(cache/"ids.json")
    queries = questions(cache/"queries.npz")
    qs = list(queries.values())
    assert digest(cache/"queries.npz") == load(cache/"encoding.json")["sha256"]["queries.npz"]
    old = ROOT/"angular-diagnostics"/name/"scores.npz"
    assert digest(old) == load(ROOT/"role-support/summary.json")["inputs"][str(old)]
    with np.load(old) as archive:
        assert list(archive["keys"]) == list(queries)
        truth, group = archive["truth"], archive["group"]
        baseline = {k:archive[k] for k in ("full","ward128")}
    fixed = FOLDERS[name]
    methods = load(fixed/"summary.json")["methods"]
    for method, k in [("full",1024), ("ward128",128)]:
        matrix = read_index(fixed, method, ids, k, methods[method])
        scores = scan(qs, matrix)
        path = fixed/(method+"-rankings.json")
        ranks = load(path)
        assert digest(path) == methods[method]["rankings_sha256"]
        np.testing.assert_array_equal(np.argsort(-scores, kind="stable")[:, :100],
                                      [ranks[q]["top100"] for q in queries])
        np.testing.assert_allclose(scores, baseline[method], rtol=0, atol=cfg["precision"])
        baseline[method] = scores
        if method == "full":
            del matrix
    q = np.arange(len(qs))[:, None]
    order = np.argsort(-baseline["full"], kind="stable")
    p, r = order[:, :5].repeat(5, 1), np.tile(order[:, 5:10], (1, 5))
    valid = truth[q, p] & ~truth[q, r]
    base = baseline["ward128"]
    wrong = valid & (base[q, p]-base[q, r] < -cfg["precision"])
    assert (valid.sum(), wrong.sum()) == ((1558,126) if name == "economics" else (450,16))
    print(name, "replayed", valid.sum(), wrong.sum(), flush=True)
    ward = matrix
    previous = ROOT/"angular-candidates"/name
    assert digest(previous/"states.npz") == load(previous/"manifest.json")["choices"]
    with np.load(previous/"states.npz") as prev:
        for ai in range(2):
            old_indices = table["menu_original"][:, ai] - 1
            a = np.arange(len(ids))[:, None]
            np.testing.assert_array_equal(table["members"][a, old_indices], prev["patches"])
            np.testing.assert_array_equal(table["slots"][a, old_indices], prev["slots"][:, :16])
            np.testing.assert_array_equal(table["vectors"][:, ai][a, old_indices],
                                          prev["vectors"][:, 16*(1-ai):16*(2-ai)])
    tokens = torch.cat(qs)
    weights = torch.zeros((len(qs),len(tokens)), device="cuda", dtype=torch.float64)
    offset = 0
    for i, item in enumerate(qs):
        weights[i, offset:offset+len(item)] = 1
        offset += len(item)
    width = table["slots"].shape[1]
    changes = np.zeros((2, len(qs), len(ids), width+1), dtype=np.float64)
    start = sync_clock()
    for j, ref in enumerate(ward):
        n = int((table["members"][j] >= 0).sum())
        slots = np.tile(table["slots"][j, :n].astype(int), 2)
        vectors = table["vectors"][j, :, :n].reshape(-1, 128)
        _, diff = response(tokens, ref, slots, vectors)
        changes[:, :, j, 1:n+1] = (weights @ diff.double()).cpu().numpy().reshape(len(qs), 2, n).transpose(1,0,2)
    results = dict(valid=int(valid.sum()), wrong=int(wrong.sum()), response_seconds=sync_clock()-start,
                   width=width, scans={}, ward_bytes=methods["ward128"]["index_bytes"])
    assert np.isfinite(changes).all()
    np.save(out/"changes.npy", changes)
    data = dict(keys=np.array(list(queries)), group=group, truth=truth, **baseline)
    page = np.arange(len(ids))
    origin = fixed/"ward128"
    original = ward.cpu().numpy().astype(np.float16)
    scan(qs[:1], ward)
    for key, expected in summary["policies"].items():
        folder = src/key
        assert all(digest(origin/k) == digest(folder/k) for k in ["layout.json","ids.json"])
        size = sum(f.stat().st_size for f in folder.iterdir())
        assert size == results["ward_bytes"] == expected["bytes"]
        assert digest(folder/"pages.fp16") == expected["sha256"]
        ai = int(key.split("_")[1])
        decisions = table["decision_"+key]
        edits = np.flatnonzero(decisions)
        slots = table["slots"][edits, decisions[edits]-1]
        check_matrix = original.copy()
        check_matrix[edits, slots] = table["vectors"][edits, ai, decisions[edits]-1]
        real = np.fromfile(folder/"pages.fp16", np.float16).reshape(original.shape)
        np.testing.assert_array_equal(check_matrix, real)
        vectors = torch.from_numpy(real).cuda().float()
        start = sync_clock()
        actual = scan(qs, vectors)
        duration = sync_clock()-start
        approx = base + changes[ai, :, :, :][:, page, decisions]
        err = float(np.max(abs(approx-actual)))
        assert err < cfg["precision"]
        top_errors = int((np.argsort(-approx, kind="stable")[:, :5] !=
                          np.argsort(-actual, kind="stable")[:, :5]).any(1).sum())
        results["scans"][key] = dict(seconds=duration, bytes=size, max_error=err, top_errors=top_errors)
        data[key] = actual
    np.savez(out/"scores.npz", **data)
    results.update(peak_allocated=torch.cuda.max_memory_allocated(),
                   scores=digest(out/"scores.npz"), changes=digest(out/"changes.npy"))
    save(out/"summary.json", results)
    print(name, len(results["scans"]), "max error", max(s["max_error"] for s in results["scans"].values()),
          "top differences", sum(s["top_errors"] for s in results["scans"].values()), flush=True)


@torch.inference_mode()
def run(out, source):
    setup()
    cfg = load(CONFIG)
    check(load(source/"sealed.json"))
    check(load(source/"lock.json")["hashes"])
    out.mkdir(parents=True, exist_ok=False)
    files = [CONFIG, source/"sealed.json", Path(__file__), Path("src/scoring/maxsim.py"),
             ROOT/"role-support/summary.json"]
    for name in cfg["sources"]:
        files += [ROOT/(name+"-embeddings")/"queries.npz", ROOT/"angular-diagnostics"/name/"scores.npz",
                  FOLDERS[name]/"full"/"pages.fp16", ROOT/"angular-candidates"/name/"states.npz"]
    record(out/"lock.json", files)
    for name in cfg["sources"]:
        (out/name).mkdir()
        replay(cfg, name, source/name, out/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.output, args.source)
