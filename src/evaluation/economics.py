"""Check per-query retrieval metrics, intent averages and reference rankings."""
from collections import Counter
from pathlib import Path

import numpy as np

from training.summarize_economics_development import main as verify_metrics
from ..dataset.economics import read_manifest
from ..index.flat import check_index
from ..utils.files import digest, load


def check_references(cfg, out):
    root = Path(cfg["frozen_run"])
    # This project verifier recomputes all per-query metrics directly from the original qrels.
    verify_metrics(root, out / "paired.json")
    assert load(out / "paired.json") == load(root / "paired-intent-summary.json")
    corpus, ids, languages, groups, label_count = read_manifest(cfg)
    frozen = root / "frozen"
    report = load(frozen / "report.json")
    hashes = load(cfg["frozen_diagnostic"])["index_sha256"]
    results = {}
    for method, k in [("full", 1024), ("ward128", 128)]:
        folder = frozen / method
        sizes = check_index(folder, ids, k, report[method], hashes[method])
        path = frozen / f"{method}-rankings.json"
        ranking = load(path)
        assert ranking.keys() == languages.keys()
        page_ids = set(ids)
        assert all(set(row["top100"]) <= page_ids for row in ranking.values())
        means = {}
        for key, expected in report[method]["mean"].items():
            scores = [np.mean([ranking[q]["metrics"][key] for q in g["query_ids"].values()]) for g in groups]
            np.testing.assert_allclose(scores, [i[key] for i in report[method]["per_intent"]], atol=1e-12, rtol=0)
            means[key] = float(np.mean(scores))
            assert abs(means[key] - expected) < 1e-12
        results[method] = dict(mean=means, files=sizes, index_bytes=sum(sizes.values()),
                               vectors_sha256=hashes[method], rankings_sha256=digest(path))
    return dict(pages=len(ids), documents=len({r["doc-id"] for r in corpus}), queries=len(languages),
                languages=Counter(languages.values()), intents=len(groups), qrels=label_count, references=results)
