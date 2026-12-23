"""Fixed-reference pair errors and a separate page-offset counterfactual."""
from pathlib import Path
from collections import defaultdict
import argparse
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

from .audit_edits import replay
from .diagnose_edits import CACHE, ROOT, CAL, questions, read_index
from .dataset.economics import read_manifest
from .evaluation.boundary import boundary, discounted_change, offset
from .evaluation.ranking import by_intent, paired, binary_metrics
from .encode_economics import save
from .scoring import maxsim
from .utils.files import load, digest, check_snapshot
from .verify_baselines import recompute


def summarize(full, scores, base, labels, groups, folder, name):
    rows = {}
    for q, s in scores.items():
        order = sorted(s, key=lambda i:(-s[i], i))
        prior = sorted(base[q], key=lambda i:(-base[q][i], i))
        relevant = labels[q]
        terms = discounted_change(prior, order, relevant)
        metrics = binary_metrics(order[:100], relevant)
        assert abs(sum(terms.values()) - metrics["nDCG@5"] +
                   recompute(prior[:100], relevant)["nDCG@5"]) < 1e-12
        assert all(abs(v-metrics[key]) < 1e-12 for key,v in recompute(order[:100],relevant).items())
        rows[q] = dict(metrics=metrics, top100=order[:100],
                       scores=[s[i] for i in order[:100]], **terms, **boundary(full[q],s,order,relevant))
    median = float(np.median([r["gap"] for r in rows.values()]))
    vals, means = by_intent(rows, groups)
    stats = dict(mean=means, median_gap=median)
    for key in ("margin_mae","entered","exited","shared","gap_error"):
        stats[key] = float(np.mean([r[key] for r in rows.values()]))
    for key in ("flips","eligible","harmful","swapped"):
        stats[key] = sum(r[key] for r in rows.values())
    for group, flag in [("narrow",True),("wide",False)]:
        selected = [r for r in rows.values() if (r["gap"]<=median)==flag]
        stats[group] = dict(n=len(selected), swapped=sum(r["swapped"] for r in selected))
    save(folder/f"{name}-details.json",rows)
    save(folder/f"{name}-intents.json",vals)
    matrix = {}
    for key in ("margin_mae","nDCG@5","flips"):
        matrix[key] = np.array([np.mean([rows[str(q)]["metrics"][key] if key=="nDCG@5" else
                                rows[str(q)][key] for q in group["query_ids"].values()])
                                for group in groups])
    return stats,matrix


def calibration_scores(pages, calib):
    return np.stack([maxsim(query,pages,32).cpu().numpy() for query in calib.values()])


def corrected(baseline, offsets, queries, ids):
    return {q:{pid:scores[pid]+len(queries[q])*float(delta) for pid,delta in zip(ids,offsets)}
            for q,scores in baseline.items()}


@torch.inference_mode()
def run(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=load("configs/verification.json")
    protocol_path=ROOT/"reference-audit/protocol.json"
    assert digest(protocol_path)==load(ROOT/"reference-audit/audit.json")["protocol_sha256"]
    protocol=load(protocol_path)
    ids=load(CACHE/"ids.json")
    assert all(digest(CACHE/n)==h for n,h in load(CACHE/"encoding.json")["sha256"].items())
    assert digest(CAL/"calibration.npz")==load(CAL/"encoding.json")["sha256"]
    calib=questions(CAL/"calibration.npz")
    assert len(calib)==28
    fixed=ROOT/"economics-fixed-128"
    full_meta=load(fixed/"summary.json")["methods"]["full"]
    calibration_full=calibration_scores(read_index(fixed,"full",ids,1024,full_meta),calib)
    budgets=[128,64,34]
    seeds=protocol["random_seeds"]
    sources=[Path(__file__),Path("src/evaluation/boundary.py"),Path("src/audit_edits.py"),
             Path("src/diagnose_edits.py"),protocol_path,CAL/"encoding.json",CACHE/"encoding.json",
             ROOT/"economics-transport/summary.json"]
    # Serialize calibration-only offsets before exposing evaluation queries.
    for k in budgets:
        folder=out/str(k)
        folder.mkdir()
        ref=ROOT/f"economics-fixed-{k}"
        sources.extend([ref/"summary.json",ROOT/f"economics-ward-edits/{k}/summary.json"])
        meta=load(ref/"summary.json")["methods"][f"ward{k}"]
        page=read_index(ref,f"ward{k}",ids,k,meta)
        compressed=calibration_scores(page,calib)
        bias=offset(calibration_full,compressed,[len(v) for v in calib.values()])
        assert np.isfinite(bias).all()
        bias.tofile(folder/"offset.fp32")
        for seed in seeds:
            np.random.Generator(np.random.PCG64(seed)).permutation(bias).tofile(folder/f"shuffle_{seed}.fp32")
    data=Path(cfg["economics"])
    assert check_snapshot(data)==load(CACHE/"encoding.json")["snapshots"]["economics"]
    _,pages,languages,groups,_=read_manifest(dict(load(cfg["reference_inputs"]),economics=data))
    queries=questions(CACHE/"queries.npz")
    assert ids==pages and queries.keys()==languages.keys()
    file,=(data/"qrels").glob("*.parquet")
    labels=defaultdict(set)
    for r in pq.read_table(file,columns=["query-id","corpus-id","score"]).to_pylist():
        assert r["score"]==2
        labels[str(r["query-id"])].add(r["corpus-id"])
    def scan(path,name,k):
        meta=load(path/"summary.json")["methods"][name]
        return replay(path,name,meta,ids,queries,labels,k)[1]
    full=scan(fixed,"full",1024)
    for k in budgets:
        folder=out/str(k)
        ref=ROOT/f"economics-fixed-{k}"
        ward=scan(ref,f"ward{k}",k)
        methods={"ward":ward}
        for name in ("cut","member"):
            methods[name]=scan(ROOT/f"economics-ward-edits/{k}",name,k)
        if k==128:
            for name in ("demand_transport","uniform_transport"):
                methods[name]=scan(ROOT/"economics-transport",name,k)
        shuffles=[f"shuffle_{s}" for s in seeds]
        for name in ["offset",*shuffles]:
            path=folder/(name+".fp32")
            sources.append(path)
            assert path.stat().st_size == 4*len(ids)
            bias=np.fromfile(path,dtype="<f4")
            assert abs(float(bias.mean()))<1e-7
            methods[name]=corrected(ward,bias,queries,ids)
        results,values={},{}
        for name,scores in methods.items():
            results[name],values[name]=summarize(full,scores,ward,labels,groups,folder,name)
        assert len({v["eligible"] for v in results.values()})==1
        contrasts={}
        tests=[(n,"ward") for n in methods if n!="ward"]+[("offset","shuffle_mean")]
        values["shuffle_mean"]={m:np.mean([values[n][m] for n in shuffles],axis=0) for m in values["ward"]}
        for name,control in tests:
            contrasts[name+"_minus_"+control]={m:paired(values[name][m],values[control][m],
                 protocol["paired_bootstrap"]) for m in values["ward"]}
        result=dict(methods=results,contrasts=contrasts,offset_bytes=4*len(ids),pairs=25*len(queries))
        save(folder/"summary.json",result)
        print(k,contrasts["offset_minus_ward"],flush=True)
    save(out/"settings.json",dict(command=sys.argv,torch=torch.__version__,device=torch.cuda.get_device_name(),
         sha256={str(p):digest(p) for p in sources},peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
