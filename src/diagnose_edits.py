"""Paired Economics diagnostics on fixed, calibration-only Ward edits."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import scipy
import torch

from .compression.ward_edits import prepare, best, errors
from .dataset.economics import read_manifest
from .encode_economics import save, sync_clock
from .evaluate import build, retrieve
from .evaluation.ranking import binary_metrics, by_intent, paired
from .utils.files import load, digest, check_snapshot
from .verify_baselines import recompute

ROOT = Path("runs")
CACHE = ROOT / "economics-embeddings"
CAL = ROOT / "query-calibration"
KINDS = ("cut", "member")


def questions(path):
    with np.load(path, allow_pickle=False) as f:
        return {q: torch.from_numpy(f[q]).cuda() for q in f.files}


def pack(rows):
    tokens = torch.cat(list(rows.values()))
    weights = torch.cat([torch.full((len(t),), 1/(len(t)*len(rows)), dtype=torch.float64)
                         for t in rows.values()]).cuda()
    assert abs(weights.sum().item()-1) < 1e-10
    return tokens, weights


def read_index(folder, name, ids, k, report):
    index = folder / name
    path = index / "pages.fp16"
    assert load(index / "ids.json") == ids and digest(path) == report["vectors_sha256"]
    assert sum(p.stat().st_size for p in index.iterdir()) == report["index_bytes"]
    return torch.from_numpy(np.fromfile(path, np.float16).reshape(len(ids), k, 128)).cuda().float()


def select(out, k, ids, raw, full, ward, calib, seeds):
    out.mkdir()
    tokens, weights = pack(calib)
    rng = {kind: {s: np.random.Generator(np.random.PCG64(s)) for s in seeds} for kind in KINDS}
    banks = {name: [] for kind in KINDS for name in [kind] + [f"{kind}_random_{s}" for s in seeds]}
    records = []
    start = sync_clock()
    for i, pid in enumerate(ids):
        edits = prepare(raw[i], k)
        if not torch.equal(edits.baseline, ward[i]):
            raise ValueError(f"Page {pid} does not reproduce the reference")
        target = (full[i] @ tokens.T).amax(0)
        base, losses = edits.losses(tokens, weights, target)
        record = dict(page=pid, original=base, merge=edits.merge)
        for kind, values in losses.items():
            selected = best(base, values)
            options = {kind: selected}
            for seed in seeds:
                options[f"{kind}_random_{seed}"] = (int(rng[kind][seed].integers(len(values)))
                                                    if selected is not None else None)
            for name, choice in options.items():
                page = edits.materialize(kind, choice)
                expected = float(values[choice]) if choice is not None else base
                actual = errors((page @ tokens.T).amax(0), target, weights).item()
                assert abs(actual-expected) < 1e-6
                banks[name].append(page)
                arg = edits.splits if kind == "cut" else edits.members
                record[name] = dict(count=len(values), choice=choice, loss=actual,
                                    split_or_patch=int(arg[choice]) if choice is not None else None)
        records.append(record)
        if i % 100 == 0:
            print(k, "pages", i+1, flush=True)
    duration = sync_clock()-start
    save(out / "edits.json", records)
    results = {}
    for name, bank in banks.items():
        matrix, result = build(out / name, bank, ids, k, lambda x: x)
        assert torch.equal(matrix, torch.stack(bank))
        result.update(changed=sum(row[name]["choice"] is not None for row in records),
                      calibration_mae=float(np.mean([row[name]["loss"] for row in records])))
        results[name] = result
    save(out / "selection.json", dict(seconds=duration, methods=results,
         ward_calibration_mae=float(np.mean([r["original"] for r in records]))))


def peaks(matrix, tokens):
    return torch.cat([(p @ tokens.T).amax(1) for p in matrix.split(8)])


def transitions(full, ward, rows, labels):
    transitions = []
    for q, reference in ward.items():
        positive = labels[q]
        f, w, r = (set(x[q]["top100"][:5]) & positive for x in (full, ward, rows))
        key = "nDCG@5"
        transitions.append(dict(query=q, recovered=sorted((f-w) & r), lost_retained=sorted((f & w)-r),
                                lost_gains=sorted((w-f)-r), new=sorted(r-w-f),
                                delta=rows[q]["metrics"][key]-reference["metrics"][key]))
    return transitions


def score(out, k, ids, groups, labels, queries, protocol, full, ward, ref):
    selection = load(out / "selection.json")
    reports = selection["methods"]
    tokens, weights = pack(queries)
    target = peaks(full, tokens)
    scores = {}
    original = ROOT / f"economics-fixed-{k}"
    refs = {}
    for name in ("full", f"ward{k}"):
        path = original / f"{name}-rankings.json"
        assert digest(path) == ref[name]["rankings_sha256"]
        refs[name] = load(path)
    old = refs[f"ward{k}"]
    for name in ["ward", *reports]:
        report = {} if name == "ward" else reports[name]
        if name == "ward":
            matrix = ward
        else:
            assert report["index_bytes"] == ref[f"ward{k}"]["index_bytes"]
            matrix = read_index(out, name, ids, k, report)
        rows, times = retrieve(matrix, np.array(ids), queries, protocol["retrieval"], protocol["timing"])
        for q, row in rows.items():
            if name == "ward":
                assert row["top100"] == old[q]["top100"]
                np.testing.assert_allclose(row["scores"], old[q]["scores"], atol=1e-5, rtol=0)
            row["metrics"] = binary_metrics(row["top100"], labels[q])
            independent = recompute(row["top100"], labels[q])
            assert all(abs(estimated-independent[key]) < 1e-12 for key, estimated in row["metrics"].items())
        values, mean = by_intent(rows, groups)
        scores[name] = np.array([v["nDCG@5"] for v in values])
        path = out / f"{name}-rankings.json"
        save(path, rows)
        changes = transitions(refs["full"], old, rows, labels)
        save(out / (name+"-transitions.json"), changes)
        report.update(mean=mean, scan_seconds=times, rankings_sha256=digest(path),
                      evaluation_mae=errors(peaks(matrix, tokens), target, weights).mean().item(),
                      transitions={field:sum(len(r[field]) for r in changes)
                                   for field in ("recovered","lost_retained","lost_gains","new")})
        save(out / (name+"-metrics.json"), dict(report, per_intent=values))
        reports[name] = report
    contrasts = {}
    for kind in KINDS:
        random = np.stack([scores[f"{kind}_random_{s}"] for s in protocol["random_seeds"]])
        for label, baseline in (("ward", scores["ward"]), ("random", random.mean(0))):
            diff = scores[kind] - baseline
            result = paired(scores[kind], baseline, protocol["paired_bootstrap"])
            result["min_leave_one_out"] = float((diff.sum()-diff.max())/(len(diff)-1))
            contrasts[kind+"_minus_"+label] = result
    print(k, contrasts, flush=True)
    save(out / "summary.json", dict(selection, paired=contrasts, peak_bytes=torch.cuda.max_memory_allocated()))


@torch.inference_mode()
def run(output):
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    cfg = load("configs/verification.json")
    protocol_path = ROOT / "reference-audit/protocol.json"
    protocol = load(protocol_path)
    assert digest(protocol_path) == load(ROOT / "reference-audit/audit.json")["protocol_sha256"]
    meta = load(CACHE / "encoding.json")
    calibration = load(CAL / "encoding.json")
    assert all(meta["snapshots"][k] == v for k,v in calibration["snapshots"].items())
    assert all(digest(CACHE / n) == h for n,h in meta["sha256"].items())
    assert digest(CAL / "calibration.npz") == calibration["sha256"]
    manifest = ROOT / "balanced-split/calibration.json"
    assert digest(manifest) == calibration["manifest"]
    calib = questions(CAL / "calibration.npz")
    assert list(calib) == [r["group"] for r in load(manifest)] and len(calib)==28
    ids = load(CACHE / "ids.json")
    raw = torch.from_numpy(np.load(CACHE / "pages.npy")).cuda()
    assert raw.shape == (452,1024,128) and raw.dtype == torch.float32
    budgets = (128, 64, 34)
    summaries = {k: ROOT / f"economics-fixed-{k}/summary.json" for k in budgets}
    refs = {k:load(path)["methods"] for k,path in summaries.items()}
    full = read_index(summaries[128].parent, "full", ids, 1024, refs[128]["full"])
    files = [Path(p) for p in ("src/compression/ward_edits.py", "src/evaluate.py", "src/scoring/maxsim.py",
              "src/evaluation/ranking.py", "src/verify_baselines.py", "src/encode_calibration.py")]
    files += [Path(__file__), protocol_path, CAL / "encoding.json", CACHE / "encoding.json", *summaries.values()]
    save(output / "settings.json", dict(command=sys.argv, torch=torch.__version__, scipy=scipy.__version__,
         numpy=np.__version__, device=torch.cuda.get_device_name(), calibration=calibration,
         sha256={str(f):digest(f) for f in files}, protocol=protocol))
    wards = {}
    for k in budgets:
        folder = summaries[k].parent
        assert load(folder / "settings.json")["encoding"] == meta
        assert refs[k]["full"]["vectors_sha256"] == refs[128]["full"]["vectors_sha256"]
        wards[k] = read_index(folder, f"ward{k}", ids, k, refs[k][f"ward{k}"])
        select(output / str(k), k, ids, raw, full, wards[k], calib, protocol["random_seeds"])
    # No evaluation questions or judgments are used for index selection.
    data = Path(cfg["economics"])
    assert check_snapshot(data) == meta["snapshots"]["economics"]
    _, pages, languages, groups, _ = read_manifest(dict(load(cfg["reference_inputs"]), economics=data))
    assert ids == pages
    queries = questions(CACHE / "queries.npz")
    assert queries.keys() == languages.keys()
    labels = {}
    source, = (data / "qrels").glob("*.parquet")
    for r in pq.read_table(source, columns=["query-id", "corpus-id", "score"]).to_pylist():
        assert r["score"] == 2
        labels.setdefault(str(r["query-id"]), set()).add(r["corpus-id"])
    for k in budgets:
        score(output / str(k), k, ids, groups, labels, queries, protocol, full, wards[k], refs[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
