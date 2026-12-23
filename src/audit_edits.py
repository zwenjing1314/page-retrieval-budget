"""Replay persisted rankings and decompose positive page changes after compression."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

from .encode_economics import save
from .utils.files import digest, load
from .verify_baselines import recompute


def pair_sets(old, new, labels):
    sets = {"lost": [], "gained": []}
    for q in old:
        a, b = set(old[q]["top100"][:5]), set(new[q]["top100"][:5])
        for kind, before, after in (("lost", a, b), ("gained", b, a)):
            for pos in sorted((before-after) & labels[q]):
                for other in sorted((after-before) - labels[q]):
                    sets[kind].append((q, pos, other))
    return sets


@torch.inference_mode()
def replay(folder, method, meta, ids, queries, labels, k):
    index = folder / method
    assert load(index / "ids.json") == ids
    assert load(index / "layout.json") == dict(shape=[452, k, 128], dtype="float16", order="C")
    assert sum(p.stat().st_size for p in index.iterdir()) == meta["index_bytes"]
    assert digest(index / "pages.fp16") == meta["vectors_sha256"]
    file = folder / f"{method}-rankings.json"
    assert digest(file) == meta["rankings_sha256"]
    rows = load(file)
    pages = torch.from_numpy(np.fromfile(index / "pages.fp16", np.float16).reshape(452, k, 128)).cuda().float()
    scores = {}
    metrics = defaultdict(list)
    assert set(rows) == set(queries)
    for q, x in queries.items():
        score = torch.cat([(x @ block.transpose(1, 2)).amax(-1).sum(-1)
                           for block in pages.split(32)]).cpu().tolist()
        s = scores[q] = dict(zip(ids, score))
        ranked = sorted(ids, key=lambda i: (-s[i], i))[:100]
        assert ranked == rows[q]["top100"]
        np.testing.assert_allclose([s[i] for i in ranked], rows[q]["scores"], rtol=0, atol=1e-5)
        for name, value in recompute(ranked, labels[q]).items():
            assert abs(value-rows[q]["metrics"][name]) < 1e-12
            metrics[name].append(value)
    for name, values in metrics.items():
        assert abs(np.mean(values)-meta["mean"][name]) < 1e-12
    return rows, scores


def audit(out, source):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = load("configs/verification.json")
    data = Path(cfg["economics"])
    file, = (data / "qrels").glob("*.parquet")
    labels = defaultdict(set)
    for r in pq.read_table(file, columns=["query-id", "corpus-id"]).to_pylist():
        labels[str(r["query-id"])].add(r["corpus-id"])
    ids = load("runs/economics-embeddings/ids.json")
    with np.load("runs/economics-embeddings/queries.npz") as cache:
        queries = {q:torch.from_numpy(cache[q]).cuda() for q in cache.files}
    baseline = Path("runs/economics-fixed-128")
    full, target = replay(baseline, "full", load(baseline/"summary.json")["methods"]["full"],
                          ids, queries, labels, 1024)
    report = {}
    for k in [128, 64, 34]:
        folder = source / str(k)
        old = Path(f"runs/economics-fixed-{k}")
        ref = load(old / "summary.json")["methods"][f"ward{k}"]
        ward, ward_scores = replay(old, f"ward{k}", ref, ids, queries, labels, k)
        assert ward == load(folder / "ward-rankings.json")
        pairs = pair_sets(full, ward, labels)
        methods = load(folder / "summary.json")["methods"]
        actions = load(folder / "edits.json")
        assert [a["page"] for a in actions] == ids
        stats = {}
        for name, info in methods.items():
            if name != "ward":
                assert info["index_bytes"] == ref["index_bytes"]
                rows, scores = replay(folder, name, info, ids, queries, labels, k)
                kind = name.split("_")[0]
                assert all((r[name]["choice"] is None) == (r[kind]["choice"] is None) for r in actions)
                assert all(r[name]["choice"] is None or 0 <= r[name]["choice"] < r[name]["count"] for r in actions)
                assert all(r[kind]["loss"] <= r["original"]+1e-6 for r in actions)
            else:
                rows, scores = ward, ward_scores
            outcomes = {}
            for key, entries in pairs.items():
                result = []
                for q, pos, neg in entries:
                    gap = scores[q][pos]-scores[q][neg]
                    ref_gap = target[q][pos]-target[q][neg]
                    result.append(dict(query=q, positive=pos, competitor=neg, gap=gap,
                                       error=abs(gap-ref_gap), in_top5=pos in rows[q]["top100"][:5]))
                outcomes[key] = dict(pairs=len(result), ahead=sum(r["gap"]>1e-4 for r in result),
                                     margin_mae=np.mean([r["error"] for r in result]).item())
                if name in ("ward", "cut", "member"):
                    save(out / f"{k}-{name}-{key}.json", result)
            changes = [rows[q]["metrics"]["nDCG@5"]-ward[q]["metrics"]["nDCG@5"] for q in queries]
            examples = {}
            for q, pid in [("21", 212), ("22", 218), ("6", 429)]:
                examples[q] = sorted(ids, key=lambda i:(-scores[q][i],i)).index(pid)+1
            stats[name] = dict(outcomes, improved=sum(v>1e-12 for v in changes),
                               worsened=sum(v < -1e-12 for v in changes), example_ranks=examples)
        report[k] = stats
        assert stats["ward"]["lost"]["ahead"] == 0
        for method in stats:
            for q, pid in [("21", 212), ("22", 218), ("6", 429)]:
                top = load(folder / (method+"-rankings.json"))[q]["top100"]
                if pid in top:
                    assert stats[method]["example_ranks"][q] == top.index(pid)+1
        print(k, stats["cut"], flush=True)
    save(out/"audit.json", dict(command=sys.argv, source=digest(Path(__file__)), budgets=report,
                               rankings=len(queries)*(1+sum(map(len,report.values())))))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    audit(args.output, args.source)
