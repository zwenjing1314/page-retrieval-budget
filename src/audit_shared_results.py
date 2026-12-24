"""Independent CPU check of stored evidence and post-hoc selection decomposition."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .utils.files import digest, load


def binary_ndcg5(top, truth):
    # Normalized binary discounted gain for the first five only.
    discount = 1.0 / np.log2(np.arange(2., 7.))
    denom = np.sum(discount[:min(5, int(truth.sum()))])
    return np.sum(truth[top[:5]] * discount)/denom


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def audit(name, source, scored, analysis, cfg):
    raw = Path("runs")/("economics-fixed-128" if name=="economics" else "shift-retrieval")
    folder = Path("runs")/(name+"-embeddings")
    docs = len(load(folder/"ids.json"))
    base = np.fromfile(raw/"ward128/pages.fp16", np.float16).reshape(docs,128,128)
    reference = load(analysis/"summary.json")
    assert digest(analysis/"results.npz")==reference["results_sha256"]
    state = load(source/"manifest.json")
    assert digest(source/"table.npz")==state["table"]
    raw_metrics = load(scored/"summary.json")
    assert digest(scored/"changes.npy")==raw_metrics["changes"]
    assert digest(scored/"scores.npz")==raw_metrics["scores"]
    with np.load(source/"table.npz") as z:
        tab = dict(z)
    with np.load(analysis/"results.npz") as z:
        results = dict(z)
    with np.load(scored/"scores.npz") as z:
        saved = dict(z)
    with np.load(folder/"queries.npz") as z:
        tokens = [z[q].astype(float) for q in saved["keys"]]
    if name == "economics":
        labels = load("runs/merge-replay/metadata.json")["labels"]
        truth = np.array([np.isin(np.arange(docs),labels[q]) for q in saved["keys"]])
    else:
        truth = np.array([np.arange(docs)==int(q) for q in saved["keys"]])
    np.testing.assert_array_equal(truth,saved["truth"])
    groups = saved["group"]
    g = np.unique(groups)
    ward = saved["ward128"]
    ids, pages = np.arange(len(ward)), np.arange(docs)
    original = np.lexsort((np.broadcast_to(pages,ward.shape), -ward))
    delta = np.load(scored/"changes.npy", mmap_mode="r")
    nd = np.array([binary_ndcg5(row,t) for row,t in zip(original,truth)])
    close(nd.mean(),reference["ward"])
    qcount = 0
    for key, spec in state["policies"].items():
        index = source/key
        assert digest(index/"pages.fp16")==spec["sha256"]
        assert sum(f.stat().st_size for f in index.iterdir())==raw_metrics["ward_bytes"]
        scores = saved[key]
        top = np.lexsort((np.broadcast_to(pages,scores.shape),-scores))[:,:100]
        np.testing.assert_array_equal(top,results["top_deploy_"+key])
        vals = np.array([binary_ndcg5(row,t) for row,t in zip(top,truth)])
        close(vals,results["query_deploy_"+key][:,0])
        close(vals.mean(),reference["deploy"][key]["ndcg"])
        rec = np.column_stack([truth[ids[:,None],top[:,:depth]].sum(1)/truth.sum(1) for depth in (5,10,100)])
        close(rec,results["query_deploy_"+key][:,2:5])
        qcount += len(ids)
    tab_ids = tab["slots"]
    evidence = dict(deployed_rankings=qcount, checks={}, ablations={}, contrasts={})
    compact = []
    for ai,angle in enumerate(cfg["angles"]):
        evidence["ablations"][str(angle)] = ab = {}
        events = results[f"events_{ai}"]
        actual = {}
        err = 0.
        # Full dot products in float64, recompute a whole page without using the runner-up formula.
        for i, p, k, _, _ in events:
            ref = base[p].astype(float)
            old = (tokens[i]@ref.T).max(1).sum()
            ref[tab_ids[p,k-1]] = tab["vectors"][p, ai, k-1]
            new = (tokens[i]@ref.T).max(1).sum()
            err = max(err,abs(new-old-delta[ai,i,p,k]))
            row = ward[i].copy()
            row[p] += delta[ai,i,p,k]
            order = np.lexsort((pages,-row))
            change = binary_ndcg5(order,truth[i])-nd[i]
            if abs(change)>1e-12:
                actual[i,p,k] = change
        assert err < cfg["precision"]
        sparse = results[f"nonzero_{ai}"]
        assert len(sparse)==len(actual)
        close(np.array([actual[int(i),int(p),int(k)] for i,p,k,_ in sparse]),sparse[:,3])
        check = dict(float64_max_error=err, checked_events=len(events), nonzero=len(actual))
        # Check that the runner did not omit a possible rank change, including exact ID ties.
        all_changes = 0
        saved_events = set(map(tuple, events[:,:3]))
        for i,row in enumerate(original):
            for p in np.where(ward[i]+delta[ai,i].max(1)>=ward[i,row[4]])[0]:
                other = row[:6][row[:6]!=p][:5]
                values = ward[i,p]+delta[ai,i,p]
                rank = (values[:,None] < ward[i,other]).sum(1)
                rank += ((values[:,None] == ward[i,other]) & (p>other)).sum(1)
                moved = np.where(rank!=rank[0])[0]
                all_changes += len(moved)
                assert all((i,p,k) in saved_events for k in moved)
        check["rank_changes"] = all_changes
        evidence["checks"][str(angle)] = check
        for scheme, info in reference["diagnostics"][str(angle)].items():
            ids_by_page = tab["menu_"+scheme][:,ai]
            util = np.zeros((len(g),docs,ids_by_page.shape[1]+1))
            lookup = [{v:j+1 for j,v in enumerate(cand)} for cand in ids_by_page]
            for (i,p,k), gain in actual.items():
                if k in lookup[p]:
                    util[groups[i],p,lookup[p][k]] += gain/(groups==groups[i]).sum()
            shared = util.mean(0).max(1)
            unlocked = util.max(2).mean(0)
            chosen = results[f"choices_oracle_{scheme}_{ai}"]
            cols = [lookup[p].get(k,0) for p,k in enumerate(chosen)]
            close(util.mean(0)[pages,cols],shared)
            close(shared,results[f"local_oracle_{scheme}_{ai}"][:,2])
            close(unlocked,results[f"local_oracle_{scheme}_{ai}"][:,1])
            combined = ward + delta[ai][:,pages,chosen]
            top = np.lexsort((np.broadcast_to(pages,combined.shape),-combined))[:,:5]
            np.testing.assert_array_equal(top,results[f"top_oracle_{scheme}_{ai}"][:,:5])
            ndcg = np.array([binary_ndcg5(row,t) for row,t in zip(top,truth)])
            close(ndcg,results[f"query_oracle_{scheme}_{ai}"][:,0])
            close((ndcg-nd).mean(),info["joint"]["delta"])
            compact.append(dict(source=name,angle=angle,menu=scheme,actions=ids_by_page.shape[1],
                           diagnostic_only=True,local_free=unlocked.sum(),local_shared=shared.sum(),
                           shared_pages=info["shared_pages"], conflict_pages=info["conflict_pages"],
                           local_repairs=info["repairs"], local_returns=info["returns"],
                           joint_ndcg=ndcg.mean(), joint_delta=(ndcg-nd).mean(), repaired=info["joint"]["repaired"],
                           introduced=info["joint"]["introduced"]))
            if scheme not in cfg["deploy"]:
                continue
            code = f"{scheme}_{ai}"
            picked = tab["decision_"+code]
            assert all(k == 0 or k in lookup[p] for p,k in enumerate(picked))
            cols = [lookup[p].get(k,0) for p,k in enumerate(picked)]
            outcomes = util.mean(0)[pages,cols]
            benefit = outcomes.clip(min=0).sum()
            harm = (-outcomes).clip(min=0).sum()
            assert np.all(shared + cfg["utility_tie"] >= outcomes)
            close(shared.sum()-outcomes.sum(), shared.sum()-benefit+harm)
            control = reference["deploy"][code]
            stats = dict(pages=int((picked>0).sum()), positive=int((outcomes>1e-12).sum()),
                         negative=int((outcomes< -1e-12).sum()), local=float(outcomes.sum()),
                         retained_benefit=float(benefit), harm=float(harm), missed=float(shared.sum()-benefit),
                         joint_delta=control["delta"], interaction=float(control["delta"]-outcomes.sum()))
            if scheme in cfg["matched_random"]:
                changes = []
                for seed in cfg["seeds"]:
                    key = f"{code}_random_{seed}"
                    alt = tab["decision_"+key]
                    np.testing.assert_array_equal(alt>0,picked>0)
                    assert all(k == 0 or k in lookup[p] for p,k in enumerate(alt))
                    changes.append(reference["deploy"][key]["delta"])
                stats.update(random_deltas=changes, random_mean=float(np.mean(changes)),
                             random_sd=float(np.std(changes,ddof=1)),
                             over_random=float(control["delta"]-np.mean(changes)))
            ab[scheme] = stats
        for prefix in ("slots","members"):
            values = [reference["diagnostics"][str(angle)][f"{prefix}_{seed}"]
                      for seed in cfg["seeds"]]
            evidence["contrasts"][f"{prefix}_{ai}"] = {
                metric: dict(mean=float(np.mean(arr)),sd=float(np.std(arr,ddof=1)),values=arr)
                for metric,arr in (
                    ("shared", [m["shared_sum"] for m in values]),
                    ("joint", [m["joint"]["delta"] for m in values]))}
    return evidence, compact


def run(out, source, scored, analysis):
    config = Path("configs/shared_actions.json")
    cfg = load(config)
    out.mkdir(exist_ok=False,parents=True)
    records = []
    audit_log = dict(command=sys.argv, seeds=cfg["seeds"], sources={})
    inputs = [Path(__file__), config, source/"sealed.json", scored/"lock.json", analysis/"lock.json"]
    for name in cfg["sources"]:
        result, rows = audit(name,source/name,scored/name,analysis/name,cfg)
        audit_log["sources"][name] = result
        inputs.extend([source/name/"manifest.json",scored/name/"summary.json",analysis/name/"summary.json"])
        records.extend(rows)
        print(name,result["deployed_rankings"],result["checks"],flush=True)
    with (out/"diagnostics.csv").open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    audit_log["hashes"] = {str(f):digest(f) for f in inputs+[out/"diagnostics.csv"]}
    with (out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(audit_log, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("output","source","scored","analysis"):
        parser.add_argument(param,type=Path)
    args = parser.parse_args()
    run(args.output,args.source,args.scored,args.analysis)
