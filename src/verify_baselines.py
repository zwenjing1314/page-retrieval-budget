"""Independently recalculate binary metrics from saved ranks and original judgments."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics

import numpy as np
import pyarrow.parquet as pq

from .utils.files import digest, load


def recompute(ids, positives):
    ranks = [i for i, value in enumerate(ids, 1) if value in positives]
    scores = {}
    for depth in (5, 10, 100):
        hit = [i for i in ranks if i <= depth]
        scores[f"Recall@{depth}"] = len(hit) / len(positives)
        if depth != 100:
            ideal = sum(1/math.log2(i + 1) for i in range(1, min(len(positives), depth) + 1))
            scores[f"nDCG@{depth}"] = sum(1/math.log2(i + 1) for i in hit) / ideal
    return scores


def verify(folder):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    cfg = load("configs/verification.json")
    source = load(cfg["reference_inputs"])
    data = Path(cfg["economics"])
    groups = load(source["intent_mapping"])
    corpus, = (data / "corpus").glob("*.parquet")
    page_ids = sorted(pq.read_table(corpus, columns=["corpus-id"]).column(0).to_pylist())
    labels, = (data / "qrels").glob("*.parquet")
    judgments = defaultdict(set)
    for r in pq.read_table(labels, columns=["query-id", "corpus-id", "score"]).to_pylist():
        assert r["score"] == 2
        judgments[str(r["query-id"])].add(r["corpus-id"])
    summary = load(folder / "summary.json")
    settings = load(folder / "settings.json")
    capacity = settings["capacity"]
    expected = {"full", f"ward{capacity}", "sequential", "random_0", "random_1", "random_2"}
    if capacity in (64, 128):
        expected.add("spatial")
    assert expected == summary["methods"].keys()
    assert len(judgments) == 232 and len(groups) == 58 and len(page_ids) == 452
    for method, info in summary["methods"].items():
        path = folder / method
        assert load(path / "ids.json") == page_ids
        k = 1024 if method == "full" else capacity
        assert load(path / "layout.json") == dict(shape=[452, k, 128], order="C", dtype="float16")
        files = {p.name: p.stat().st_size for p in path.iterdir()}
        assert files == info["files"] and sum(files.values()) == info["index_bytes"]
        assert files["pages.fp16"] == 452*k*128*2
        assert digest(path / "pages.fp16") == info["vectors_sha256"]
        rank_path = folder / (method + "-rankings.json")
        assert digest(rank_path) == info["rankings_sha256"]
        rankings = load(rank_path)
        assert rankings.keys() == judgments.keys()
        recalculated = {}
        for q, r in rankings.items():
            ids, scores = r["top100"], r["scores"]
            assert len(ids) == len(set(ids)) == len(scores) == 100 and set(ids) <= set(page_ids)
            pairs = list(zip([-s for s in scores], ids))
            assert all(map(math.isfinite, scores)) and pairs == sorted(pairs)
            recalculated[q] = recompute(ids, judgments[q])
            for metric, value in recalculated[q].items():
                assert abs(value - r["metrics"][metric]) < 1e-12
        per_intent = load(folder / (method + "-metrics.json"))["per_intent"]
        for metric, mean in info["mean"].items():
            values = [statistics.mean(recalculated[str(i)][metric] for i in g["query_ids"].values())
                      for g in groups]
            np.testing.assert_allclose(values, [r[metric] for r in per_intent], rtol=0, atol=1e-12)
            assert abs(statistics.mean(values) - mean) < 1e-12
        print(method, len(rankings), "rankings verified,", sum(files.values()), "bytes")
    for metric, item in summary["random"].items():
        samples = [summary["methods"][f"random_{s}"]["mean"][metric] for s in range(3)]
        assert abs(statistics.mean(samples) - item["mean"]) < 1e-12
        assert abs(statistics.stdev(samples) - item["sample_sd"]) < 1e-12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
