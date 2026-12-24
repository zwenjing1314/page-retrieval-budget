"""Independently verify the frozen HR runs from saved ranks and official judgments."""
import argparse
from collections import Counter, defaultdict
import csv
from math import fsum, log2
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq

from .utils.files import digest, load
from .encode_economics import save

ROOT = Path("runs")
RUN = ROOT / "hr-retrieval"
CACHE = ROOT / "hr-embeddings"


def evaluate_ranks(order, grades):
    if len(order) != 100 or len(set(order)) != 100 or not grades:
        raise ValueError("Expected a unique top hundred and nonempty labels")
    if set(grades.values()) - {1, 2}:
        raise ValueError("Unexpected grade")
    hits = [(r, grades[p]) for r,p in enumerate(order,1) if p in grades]
    two = sum(g == 2 for g in grades.values())
    scores = {}
    for depth in (5,10,100):
        top = [(r,g) for r,g in hits if r<=depth]
        scores[f"Recall@{depth}"] = len(top)/len(grades)
        if depth<=10:
            ideal = fsum((2 if i<=two else 1)/log2(1+i) for i in range(1,min(depth,len(grades))+1))
            scores[f"nDCG@{depth}"] = fsum(g/log2(1+r) for r,g in top)/ideal
    return scores, hits[0][0] if hits else None


def verify_contrast(delta, stats, cfg):
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    sample_means = [delta[rng.integers(len(delta),size=len(delta))].mean()
                    for _ in range(cfg["repetitions"])]
    ci = np.percentile(sample_means, np.asarray(cfg["quantiles"])*100)
    np.testing.assert_allclose([delta.mean(),*ci],[stats["mean"],*stats["interval"]],rtol=0,atol=1e-12)
    assert sum(delta>1e-12)==stats["improved"] and sum(delta< -1e-12)==stats["worsened"]
    assert sum(abs(delta)<=1e-12)==stats["tied"]


def audit(out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    summary = load(RUN/"summary.json")
    lock = load(ROOT/"hr-protocol/lock.json")
    assert all(digest(Path(f))==h for f,h in lock["inputs"].items())
    assert list(summary["methods"])==lock["methods"] and lock["primary"] in summary["contrasts"]
    assert load(RUN/"settings.json")["protocol_sha256"]==lock["protocol_sha256"]
    enc = load(CACHE/"encoding.json")
    assert enc["protocol_sha256"]==lock["protocol_sha256"] and enc["revision"]==lock["revision"]
    assert all(digest(CACHE/f)==h for f,h in enc["sha256"].items())
    for run in (RUN,CACHE):
        proc = load(ROOT/(run.name+"-process")/"process.json")
        assert not proc["timeout"] and proc["exit_code"]==0
    inputs = load(ROOT/"balanced-split/external-lock.json")["external_inputs"]
    parts = {Path(f).parent.name:Path(f) for f in inputs if "/vidore_v3_hr/" in f}
    assert len(parts)==4 and all(digest(p)==inputs[p.as_posix()] for p in parts.values())
    pids = sorted(pq.read_table(parts["corpus"],columns=["corpus_id"])["corpus_id"].to_pylist())
    qids = sorted(pq.read_table(parts["queries"],columns=["query_id"],filters=[("language","=","english")])
                  ["query_id"].to_pylist())
    assert len(set(pids))==len(pids)==1110 and len(set(qids))==len(qids)==318
    assert dict(queries=qids,pages=pids)==load(ROOT/"source-competition/ids.json")
    labels = defaultdict(dict)
    relevant = pq.read_table(parts["qrels"],columns=["query_id","corpus_id","score"],
                             filters=[("query_id","in",qids)])
    for q,p,g in zip(*(relevant[k].to_pylist() for k in relevant.column_names)):
        assert p in pids and p not in labels[q] and g in (1,2)
        labels[q][p] = g
    assert sorted(labels)==qids
    out.mkdir(exist_ok=False,parents=True)
    records, verified = {}, {}
    for name,info in summary["methods"].items():
        idx = RUN/name
        sizes = {p.name:p.stat().st_size for p in idx.iterdir()}
        assert sizes==info["files"] and sum(sizes.values())==info["index_bytes"]
        assert info["verified"]==len(qids) and load(idx/"ids.json")==pids
        assert sizes["pages.fp16"]==2*128*info["capacity"]*len(pids)
        assert digest(idx/"pages.fp16")==info["vectors_sha256"]
        assert abs(info["qps"]-len(qids)/sorted(info["seconds"])[1])<1e-8
        path = RUN/(name+"-rankings.json")
        assert digest(path)==info["rankings_sha256"]
        rows = load(path)
        assert list(rows)==list(map(str,qids))
        scores, first, any5 = [], 0, 0
        valid = set(pids)
        for qid in qids:
            r = rows[str(qid)]
            order = r["top100"]
            assert set(order)<=valid and len(r["scores"])==100 and np.isfinite(r["scores"]).all()
            assert order==[pid for _,pid in sorted(zip((-v for v in r["scores"]),order))]
            metrics,pos = evaluate_ranks(order,labels[qid])
            assert pos== (r["first_hit"] if r["first_hit"]<=100 else None)
            first+=int(pos==1)
            any5+=int(metrics["Recall@5"]>0)
            assert all(abs(metrics[m]-r["metrics"][m])<1e-12 for m in lock["metrics"])
            scores.append(metrics)
        assert first==info["first"]
        means = {m:fsum(v[m] for v in scores)/len(scores) for m in lock["metrics"]}
        assert all(abs(means[m]-info["mean"][m])<1e-12 for m in means)
        records[name]=np.array([m["nDCG@5"] for m in scores])
        verified[name]=dict(first=first, any_at_five=any5, mean=means, bytes=sum(sizes.values()))
    assert verified["magic"]["bytes"]==verified["ward128"]["bytes"]
    bootstrap = load(ROOT/"reference-audit/protocol.json")["paired_bootstrap"]
    for key,stats in summary["contrasts"].items():
        a,b = key.split("_minus_")
        x,y = records[a],records[b]
        verify_contrast(x-y,stats,bootstrap)
        assert sum((x>0)&(y==0))==stats["entered"] and sum((x==0)&(y>0))==stats["exited"]
    with (out/"paired.csv").open("x",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id","positive_pages",*records,*summary["contrasts"]])
        for i,qid in enumerate(qids):
            diffs = [records[a][i]-records[b][i] for a,b in
                     (key.split("_minus_") for key in summary["contrasts"])]
            writer.writerow([qid,len(labels[qid]),*[v[i] for v in records.values()],*diffs])
    report = dict(command=sys.argv, source=digest(Path(__file__)), lock=digest(ROOT/"hr-protocol/lock.json"),
                  summary=digest(RUN/"summary.json"), paired=digest(out/"paired.csv"),
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  checked=len(qids)*len(records), methods=verified, contrasts=len(summary["contrasts"]),
                  grades=Counter(g for d in labels.values() for g in d.values()),
                  positive_counts=Counter(map(len,labels.values())))
    save(out/"audit.json",report)
    print(report["checked"],report["grades"],report["positive_counts"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    audit(parser.parse_args().output)
