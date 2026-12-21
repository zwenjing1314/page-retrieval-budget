"""Build independent flat indexes and evaluate exact Economics retrieval."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import scipy
import torch

from .compression import WardPool
from .compression.pooling import random_prune, sequential_mean, spatial_mean
from .dataset.economics import read_manifest
from .encode_economics import check_vectors, save, sync_clock
from .evaluation.ranking import binary_metrics, by_intent, paired, rank
from .scoring import maxsim
from .utils.files import check_snapshot, digest, load


def methods(k, protocol):
    yield "full", 1024, lambda x: x
    yield f"ward{k}", k, WardPool(k)
    yield "sequential", k, lambda x: sequential_mean(x, k)
    shapes = protocol["block_shapes_height_width"]
    if str(k) in shapes:
        yield "spatial", k, lambda x: spatial_mean(x, (32, 32), shapes[str(k)])
    for seed in protocol["random_seeds"]:
        generator = np.random.Generator(np.random.PCG64(seed))
        yield f"random_{seed}", k, lambda x, rng=generator: random_prune(x, k, rng)


def build(folder, pages, ids, capacity, pool):
    folder.mkdir()
    shape = [len(ids), capacity, 128]
    start = sync_clock()
    save(folder / "ids.json", ids)
    save(folder / "layout.json", dict(shape=shape, dtype="float16", order="C"))
    path = folder / "pages.fp16"
    with path.open("xb") as stream:
        for page in pages:
            result = pool(page)
            if tuple(result.shape) != tuple(shape[1:]):
                raise ValueError("Invalid representation shape")
            check_vectors(result)
            stream.write(result.half().cpu().numpy().tobytes())
    elapsed = sync_clock() - start
    sizes = {p.name: p.stat().st_size for p in folder.iterdir()}
    if sizes["pages.fp16"] != int(np.prod(shape))*2 or load(folder / "ids.json") != ids:
        raise ValueError("Index serialization failed")
    vectors = torch.from_numpy(np.fromfile(path, dtype=np.float16).reshape(shape)).to("cuda", torch.float32)
    check_vectors(vectors)
    return vectors, dict(capacity=capacity, files=sizes, index_bytes=sum(sizes.values()),
                         vectors_sha256=digest(path), build_seconds=elapsed)


def retrieve(vectors, ids, queries, settings, timing):
    def scan():
        ordered = {}
        for key, query in queries.items():
            scores = maxsim(query, vectors, settings["page_block"]).cpu().numpy()
            indices = rank(ids, scores, settings["depth"])
            ordered[key] = dict(top100=ids[indices].tolist(), scores=scores[indices].tolist())
        return ordered

    for _ in range(timing["warmup_passes"]):
        scan()
    seconds = []
    first = None
    for _ in range(timing["measured_passes"]):
        start = sync_clock()
        rows = scan()
        seconds.append(sync_clock() - start)
        if first is not None and rows != first:
            raise ValueError("Repeated retrieval changed ranks or scores")
        first = rows
    return first, seconds


def compare_reference(name, result, rows, baseline, frozen, ids, queries, settings):
    ref = baseline["economics"]["references"][name]
    old = load(frozen / (name + "-rankings.json"))
    changed = {q: [i for i, (a, b) in enumerate(zip(r["top100"], old[q]["top100"]), 1) if a != b]
               for q, r in rows.items() if r["top100"] != old[q]["top100"]}
    error = max(float(np.max(np.abs(np.subtract(r["scores"], old[q]["scores"])))) for q, r in rows.items())
    result["reference_check"] = dict(changed_rankings=changed, max_score_error=error,
                                     identical_vectors=result["vectors_sha256"] == ref["vectors_sha256"],
                                     identical_sizes=result["files"] == ref["files"])
    if result["files"] != ref["files"] or digest(frozen / (name + "-rankings.json")) != ref["rankings_sha256"]:
        raise ValueError("Historical files or index sizes do not match")
    original = frozen / name / "pages.fp16"
    if digest(original) != ref["vectors_sha256"] or load(frozen / name / "ids.json") != ids:
        raise ValueError("Invalid historical index")
    if name == "full":
        assert not changed and error <= 1e-5 and result["reference_check"]["identical_vectors"]
    else:
        # Replay the unmodified historical index independently of Ward reconstruction.
        original_pages = np.fromfile(original, np.float16).reshape(len(ids), result["capacity"], 128)
        pages = torch.from_numpy(original_pages).to("cuda", torch.float32)
        replay, _ = retrieve(pages, np.array(ids), queries, settings,
                             {"warmup_passes": 0, "measured_passes": 1})
        assert all(replay[q]["top100"] == old[q]["top100"] for q in old)
        replay_error = max(float(np.max(np.abs(np.subtract(replay[q]["scores"], old[q]["scores"])))) for q in old)
        assert replay_error <= 1e-5
        result["reference_check"]["replay_max_score_error"] = replay_error
        assert all(r["top100"][:10] == old[q]["top100"][:10] for q, r in rows.items())
        for q, row in rows.items():
            for key, value in row["metrics"].items():
                assert abs(value - old[q]["metrics"][key]) < 1e-12
    for key, expected in ref["mean"].items():
        np.testing.assert_allclose(result["mean"][key], expected, rtol=0, atol=1e-12)


def summarize(results, capacity, protocol):
    names = [f"random_{s}" for s in protocol["random_seeds"]]
    seeds = [results[name]["mean"] for name in names]
    means = {}
    for key in seeds[0]:
        values = [row[key] for row in seeds]
        means[key] = dict(mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)))
    scores = {k: np.array([v["nDCG@5"] for v in r["per_intent"]]) for k, r in results.items()}
    scores["random_mean"] = np.mean([scores[n] for n in names], axis=0)
    contrasts = {}
    for name, base in [(f"ward{capacity}", "full"), ("spatial", "sequential")]:
        if name in scores:
            contrasts[f"{name}_minus_{base}"] = paired(scores[name], scores[base], protocol["paired_bootstrap"])
    for name in ("spatial", "sequential", "random_mean"):
        if name in scores:
            contrasts[f"{name}_minus_ward"] = paired(scores[name], scores[f"ward{capacity}"],
                                                     protocol["paired_bootstrap"])
    return dict(random=means, paired_ndcg5=contrasts)


@torch.inference_mode()
def evaluate(out, cache, capacity):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = load("configs/verification.json")
    inputs = load(cfg["reference_inputs"])
    baseline = load("runs/reference-audit/audit.json")
    recipe = Path("runs/reference-audit/protocol.json")
    if digest(recipe) != baseline["protocol_sha256"]:
        raise ValueError("Protocol changed")
    protocol = load(recipe)
    if capacity not in protocol["economics_baselines"]["euclidean_ward"]:
        raise ValueError("Unregistered capacity")
    meta = load(cache / "encoding.json")
    assert meta["snapshots"] == baseline["snapshots"] and meta["grid"] == [32, 32]
    for name, expected in meta["sha256"].items():
        if digest(cache / name) != expected:
            raise ValueError(name)
    data = Path(cfg["economics"])
    assert check_snapshot(data) == meta["snapshots"]["economics"]
    _, ids, languages, groups, _ = read_manifest(dict(inputs, economics=data))
    labels, = (data / "qrels").glob("*.parquet")
    positives = {}
    for row in pq.read_table(labels, columns=["query-id", "corpus-id", "score"]).to_pylist():
        assert row["score"] == 2
        positives.setdefault(str(row["query-id"]), set()).add(row["corpus-id"])
    assert load(cache / "ids.json") == ids
    raw = np.load(cache / "pages.npy", allow_pickle=False)
    assert raw.dtype == np.float32 and raw.shape == (len(ids), 1024, 128)
    pages = torch.from_numpy(raw).cuda()
    with np.load(cache / "queries.npz", allow_pickle=False) as archive:
        queries = {key: torch.from_numpy(archive[key]).cuda() for key in archive.files}
    assert queries.keys() == languages.keys()
    paths = [Path("src/evaluate.py"), Path("src/compression/pooling.py"), Path("training/src/compression.py"),
             Path("src/evaluation/ranking.py"), Path("src/scoring/maxsim.py"), Path("src/encode_economics.py"),
             Path("src/dataset/economics.py"), Path(cfg["reference_inputs"]), Path(inputs["intent_mapping"]),
             cache / "encoding.json", recipe]
    save(out / "settings.json", dict(command=sys.argv, capacity=capacity, encoding=meta,
         timing=protocol["timing"], retrieval=protocol["retrieval"], random_seeds=protocol["random_seeds"],
         numpy=np.__version__, torch=torch.__version__, scipy=scipy.__version__, gpu=torch.cuda.get_device_name(),
         sha256={p.as_posix(): digest(p) for p in paths}))
    results = {}
    for name, k, pool in methods(capacity, protocol):
        torch.cuda.reset_peak_memory_stats()
        print(f"Building {name}", flush=True)
        if isinstance(pool, WardPool):
            # CUDA index_add on cluster members must use a stable reduction order.
            previous = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                vectors, result = build(out / name, pages, ids, k, pool)
                repeat = WardPool(k)
                for page, stored in zip(pages, vectors, strict=True):
                    assert torch.equal(repeat(page).half().float(), stored)
                result["deterministic_ward_pages_verified"] = len(pages)
            finally:
                torch.use_deterministic_algorithms(previous)
        else:
            vectors, result = build(out / name, pages, ids, k, pool)
        rows, passes = retrieve(vectors, np.array(ids), queries, protocol["retrieval"], protocol["timing"])
        del vectors
        for q, row in rows.items():
            row["metrics"] = binary_metrics(row["top100"], positives[q])
        ranks = out / f"{name}-rankings.json"
        save(ranks, rows)
        intents, means = by_intent(rows, groups)
        result.update(mean=means, per_intent=intents, rankings_sha256=digest(ranks), scan_seconds=passes,
                      qps=len(queries)/float(np.median(passes)), peak_allocated=torch.cuda.max_memory_allocated())
        if name in baseline["economics"]["references"]:
            compare_reference(name, result, rows, baseline, Path(inputs["frozen_run"]) / "frozen",
                              ids, queries, protocol["retrieval"])
        save(out / f"{name}-metrics.json", result)
        results[name] = result
        print(name, means, result.get("reference_check"), flush=True)
    assert len({r["index_bytes"] for r in results.values() if r["capacity"] == capacity}) == 1
    summary = summarize(results, capacity, protocol)
    summary["methods"] = {m:{k:v for k,v in r.items() if k != "per_intent"} for m,r in results.items()}
    save(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    args = parser.parse_args()
    evaluate(args.output, args.cache, args.capacity)
