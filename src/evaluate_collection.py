"""Exact frozen collection benchmarks and independent on-disk replay."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import scipy
import torch

from .audit_collections import HR, SHIFT, files
from .compression import WardPool
from .compression.transport import TransportPool, prior_tokens
from .dataset.fingerprints import read_rows
from .diagnose_edits import CAL, ROOT, questions, read_index
from .encode_economics import save, sync_clock
from .evaluate import build, retrieve
from .evaluation.graded import graded_metrics, from_positions
from .evaluation.ranking import paired
from .utils.files import digest, load
from .verify_boundary import score_matrix


def judgments(name, ids, query_ids):
    paths,_ = files()
    grades = defaultdict(dict)
    reports = {}
    if name=="shift":
        data = paths[SHIFT]["data"]
        for i,r in enumerate(read_rows(data,["query","image_filename"])):
            reports[i] = Path(r["image_filename"]).parent.name
            if (r["query"] or "").strip():
                grades[str(i)][i] = 1
        assert sorted(reports)==ids and len(grades)==100
    elif name=="hr":
        pages = set(ids)
        for row in read_rows(paths[HR]["qrels"],["query_id","corpus_id","score"]):
            q,p = str(row["query_id"]),row["corpus_id"]
            if q not in query_ids:
                continue
            if row["score"] not in (1,2) or p not in pages or p in grades[q]:
                raise ValueError("Unexpected grade, page or duplicate mapping")
            grades[q][p] = row["score"]
    else:
        raise ValueError(name)
    assert set(grades)==set(query_ids)
    return grades,reports


def transport():
    config = load(ROOT/"economics-transport/settings.json")
    assert all(digest(Path(p))==h for p,h in config["source"].items())
    assert digest(CAL/"calibration.npz")==load(CAL/"encoding.json")["sha256"]
    calib = questions(CAL/"calibration.npz")
    rows = load(ROOT/"balanced-split/calibration.json")
    assert len(rows)==28 and list(calib)==[r["group"] for r in rows]
    groups = [torch.cat([calib[r["group"]] for r in rows if r["topic"]==t])
              for t in config["topic_counts"]]
    assert list(map(len,groups))==list(config["topic_counts"].values())
    return TransportPool(prior=prior_tokens(groups),**config["parameters"])


def replay(root, name, info, rows, ids, queries, grades, reports):
    page = read_index(root,name,ids,info["capacity"],info)
    layout = load(root/name/"layout.json")
    assert layout==dict(shape=list(page.shape),dtype="float16",order="C")
    scores = score_matrix(page,queries)
    for qi,q in enumerate(queries):
        row = rows[q]
        ranking = [ids[j] for j in np.argsort(-scores[qi],kind="stable")]
        assert ranking[:100]==row["top100"]
        np.testing.assert_allclose(np.sort(scores[qi])[::-1][:100],row["scores"],atol=1e-6,rtol=0)
        row["metrics"] = graded_metrics(row["top100"],grades[q])
        positions = {pid:i+1 for i,pid in enumerate(ranking)}
        check = from_positions(positions,grades[q])
        assert all(abs(v-row["metrics"][m])<1e-12 for m,v in check.items())
        row["first_hit"] = min(positions[p] for p in grades[q])
        if reports:
            positive, = grades[q]
            other = next(p for p in ranking if p!=positive)
            row["same_report_competitor"] = reports[positive]==reports[other]
            row["full_order"] = ranking
    info["verified"] = len(rows)
    info["first"] = sum(r["first_hit"]==1 for r in rows.values())
    info["mean"] = {m:float(np.mean([r["metrics"][m] for r in rows.values()])) for m in check}
    path = root/(name+"-rankings.json")
    save(path,rows)
    info["rankings_sha256"] = digest(path)


def report_effects(rows, reports):
    topics = sorted(set(reports.values()))
    groups = np.array([topics.index(reports[int(q)]) for q in rows["full"]])
    summary = {}
    for name,table in rows.items():
        assert list(table)==list(rows["full"])
        values = np.array([r["metrics"]["nDCG@5"] for r in table.values()])
        summary[name] = dict(same_report=sum(r["same_report_competitor"] for r in table.values()),
                              by_report=[float(values[groups==i].mean()) for i in range(len(topics))])
    delta = np.array(summary["ward128"]["by_report"])-summary["full"]["by_report"]
    assert np.all(np.bincount(groups)==20)
    summary["report_pages"] = [list(reports.values()).count(t) for t in topics]
    summary["leave_one_report_out"] = ((delta.sum()-delta)/(len(delta)-1)).tolist()
    return summary


@torch.inference_mode()
def run(out, collection, cache, expected):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    enc = load(cache/"encoding.json")
    assert enc["collection"]==collection and enc["protocol_sha256"]==expected
    assert enc["source"]==digest(Path("src/encode_collection.py"))
    assert all(digest(cache/n)==h for n,h in enc["sha256"].items())
    assert enc["snapshots"]==load(CAL/"encoding.json")["snapshots"]
    protocol_path = ROOT/"reference-audit/protocol.json"
    assert digest(protocol_path)==load(ROOT/"reference-audit/audit.json")["protocol_sha256"]
    protocol = load(protocol_path)
    ids = load(cache/"ids.json")
    assert ids==sorted(set(ids))
    if collection=="hr":
        lock = load(ROOT/"hr-protocol/lock.json")
        assert expected==lock["protocol_sha256"]
        assert all(digest(Path(p))==sha for p,sha in lock["inputs"].items())
        assert ids==load(ROOT/"source-competition/ids.json")["pages"]
    raw = torch.from_numpy(np.load(cache/"pages.npy",allow_pickle=False)).cuda()
    assert raw.shape==(len(ids),1024,128) and raw.dtype==torch.float32
    pools = [("full",1024,lambda x:x),("ward128",128,WardPool(128))]
    setup = 0.
    if collection=="hr":
        begin = sync_clock()
        magic = transport()
        setup = sync_clock()-begin
        pools += [("magic",128,magic),("ward64",64,WardPool(64)),("ward34",34,WardPool(34))]
        assert [n for n,_,_ in pools]==lock["methods"]
    settings = dict(command=sys.argv,protocol_sha256=expected,encoding=digest(cache/"encoding.json"),
                    sources={str(p):digest(p) for p in (Path(__file__),Path("src/evaluation/graded.py"),
                             Path("src/evaluate.py"),Path("src/verify_boundary.py"),protocol_path)},
                    torch=torch.__version__,scipy=scipy.__version__,numpy=np.__version__,
                    gpu=torch.cuda.get_device_name(),prior_seconds=setup)
    save(out/"settings.json",settings)
    methods = {}
    for name,k,pool in pools:
        matrix,info = build(out/name,raw,ids,k,pool)
        del matrix
        if name=="magic":
            assert info["files"]==methods["ward128"]["files"]
            save(out/"transport.json",pool.stats)
            info.update(empty=sum(s["empty"] for s in pool.stats),
                        target_rel=float(np.mean([s["target_mean_rel"] for s in pool.stats])))
        methods[name]=info
        print("Built",name,flush=True)
    del raw
    queries = questions(cache/"queries.npz")
    if collection=="hr":
        assert list(queries)==list(map(str,load(ROOT/"source-competition/ids.json")["queries"]))
    results = {}
    for name,info in methods.items():
        page = read_index(out,name,ids,info["capacity"],info)
        rows,secs = retrieve(page,np.array(ids),queries,protocol["retrieval"],protocol["timing"])
        info.update(seconds=secs,qps=float(len(queries)/np.median(secs)))
        results[name] = rows
        del page
    grades,reports = judgments(collection,ids,queries.keys())
    for name,info in methods.items():
        replay(out,name,info,results[name],ids,queries,grades,reports)
    pairs = [("ward128","full")]
    if collection=="hr":
        pairs.extend([("magic","ward128"),("ward64","full"),("ward34","full")])
    contrasts = {}
    for a,b in pairs:
        x,y = [np.array([results[n][q]["metrics"]["nDCG@5"] for q in queries]) for n in (a,b)]
        stats = paired(x,y,protocol["paired_bootstrap"])
        stats.update(entered=int(((x>0)&(y==0)).sum()), exited=int(((y>0)&(x==0)).sum()))
        contrasts[a+"_minus_"+b] = stats
    summary = dict(methods=methods,contrasts=contrasts,peak_bytes=torch.cuda.max_memory_allocated(),
                   reports=report_effects(results,reports) if reports else {})
    save(out/"summary.json",summary)
    print(contrasts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("collection",choices=["shift","hr"])
    parser.add_argument("cache",type=Path)
    parser.add_argument("protocol_hash")
    args=parser.parse_args()
    run(args.output,args.collection,args.cache,args.protocol_hash)
