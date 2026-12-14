"""Verify saved rankings against qrels and compare methods by underlying intent."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main(run, output):
    root = Path(__file__).resolve().parents[1]
    data = root / "toolkit-repro/data/economics_reports_v2-76fe40166ba07b1bf50457f5c6057cacdd045f10"
    qrels = {}
    for row in pq.read_table(next((data / "qrels").glob("*.parquet")),
                             columns=["query-id", "corpus-id", "score"]).to_pylist():
        assert row["score"] == 2
        qrels.setdefault(str(row["query-id"]), set()).add(row["corpus-id"])
    tables = {}
    for state, method in [("frozen", "full"), ("frozen", "ward128"), ("trained", "ward128"),
                          ("trained", "ward128-top-two")]:
        report = json.loads((run / state / "report.json").read_text())[method]
        rows = json.loads((run / state / (method+"-rankings.json")).read_text())
        assert set(rows) == set(qrels)
        for q, row in rows.items():
            ids = row["top100"]
            assert len(set(ids)) == len(ids) == 100
            for k in [5, 10, 100]:
                pos = qrels[q]
                ranks = [i for i, page in enumerate(ids[:k], 1) if page in pos]
                assert abs(row["metrics"][f"Recall@{k}"] - len(ranks)/len(pos)) < 1e-10
                if k < 100:
                    dcg = sum(1/math.log2(i+1) for i in ranks)
                    ideal = sum(1/math.log2(i+2) for i in range(min(k,len(pos))))
                    assert abs(row["metrics"][f"nDCG@{k}"] - dcg/ideal) < 1e-10
        tables[(state, method)] = np.array([v["nDCG@5"] for v in report["per_intent"]])
        assert len(tables[(state,method)]) == 58
    rng = np.random.default_rng(20261116)
    draws = rng.integers(0, 58, (10000, 58))
    result = {}
    for name, left, right in [
        ("compression", ("frozen","ward128"), ("frozen","full")),
        ("standard-training", ("trained","ward128"), ("frozen","ward128")),
        ("score-change", ("trained","ward128-top-two"), ("trained","ward128"))]:
        delta = tables[left] - tables[right]
        result[name] = dict(mean=float(delta.mean()), empirical_interval=np.quantile(
            delta[draws].mean(1), [.025,.975]).tolist(), improved=int(sum(delta>1e-12)),
            tied=int(sum(abs(delta)<=1e-12)), worsened=int(sum(delta < -1e-12)),
            best_intent=int(delta.argmax()), worst_intent=int(delta.argmin()))
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
