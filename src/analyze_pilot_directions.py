"""Blind-reading reconciliation and descriptive cross-intent direction tests, without training."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations,product
from math import comb
from pathlib import Path
import sys

import numpy as np

from .audit_pilot_pixels import save
from .prepare_pilot_checks import accepted,load_pilot
from .utils.files import digest,load


def partitions(n):
    # Every pair of complementary halves, both evaluation orders, no repeated intents.
    ix = np.arange(n)
    a = np.asarray(list(combinations(ix,n//2)),int)
    if n%2==0:
        a = a[a[:,0]==0]
    mask = np.zeros((len(a),n),float)
    mask[np.arange(len(a))[:,None],a] = 1.
    return mask


def half_stats(pos,neg,fixed,tie):
    # Use all orientations. If one side has odd size, include both relative half sizes.
    pm,nm = partitions(len(pos)),partitions(len(neg))
    pm = np.repeat(pm,len(nm),axis=0)
    nm = np.tile(nm,(len(pm)//len(nm),1))
    pm = np.concatenate([pm,pm])
    nm = np.concatenate([nm,1-nm])
    pm,nm = np.concatenate([pm,1-pm]),np.concatenate([nm,1-nm])
    def average(mask,scores):
        return (mask@ scores)/mask.sum(1,keepdims=True)
    train = average(pm,pos)-average(nm,neg)
    ptest,ntest = average(1-pm,pos),average(1-nm,neg)
    test = ptest-ntest
    def sign(vals):
        return np.where(np.abs(vals)<=tie,0,np.sign(vals))
    x,y = train[:,0]-train[:,1],test[:,0]-test[:,1]
    pred,held = sign(x),sign(y)
    # No-op wins a tie. In an unresolved directional tie, take the first candidate.
    action = np.where(train.max(1)>tie,np.where(pred<0,1,0),2)
    take = np.arange(len(action)),action
    hold = np.column_stack([test,np.zeros(len(action))])
    chosen = hold[take]
    p = np.column_stack([ptest,np.zeros(len(action))])[take]
    n = np.column_stack([ntest,np.zeros(len(action))])[take]
    assert np.allclose(p-n,chosen)
    return dict(splits=len(action),positive_groups=len(pos),negative_groups=len(neg),
           agreement=float(np.mean(pred*held>0)),tied=float(np.mean(pred*held==0)),
           signed_transfer=float(np.mean(pred*y)),with_noop=float(chosen.mean()),
           evidence=float(p.mean()),competition=float(n.mean()),no_edit=float(np.mean(action==2)),
           fixed=float(test[:,fixed].mean()),first=float(test[:,0].mean()),second=float(test[:,1].mean()),
           uniform=float(test.mean()),best_held=float(hold.max(1).mean()),
           regret=float((hold.max(1)-chosen).mean()))


def permutation(pos,neg,lengths,fixed,cfg):
    # Family-level role permutations keep counts. No assumption that they are exchangeable.
    all_values = np.concatenate((pos,neg))
    n = len(pos)
    assert comb(len(all_values),n)<=cfg["permutation_limit"]
    stats = []
    bins = np.asarray(lengths)//5
    strata = sorted(bins[:n])
    for idx in combinations(range(len(all_values)),n):
        group = np.zeros(len(all_values),bool)
        group[list(idx)] = True
        d = half_stats(all_values[group],all_values[~group],fixed,cfg["tie"])
        stats.append((d["signed_transfer"],d["with_noop"],sorted(bins[group])==strata))
    a = np.asarray(stats)
    b = a[a[:,2]==1]
    return dict(assignments=len(a),mean_transfer=float(a[:,0].mean()),mean_with_noop=float(a[:,1].mean()),
                length_assignments=len(b),length_mean_transfer=float(b[:,0].mean()) if len(b)>1 else None)


def panel(source,rows,cfg,paired):
    for name in ("lock","sealed","summary"):
        d = load(source/(name+".json"))
        for f,h in d.get("hashes",d).items():
            assert digest(Path(f))==h,f
    with np.load(source/"scores.npz") as archive:
        scores = dict(archive)
    with np.load(source/"queries.npz") as archive:
        queries = dict(archive)
    ids = list(scores["ids"])
    choices = load(source/"choices.json")
    assert list(scores["cards"])==[r["card"] for r in rows]
    assert ids==load(source/"ward128/ids.json")
    idx = np.array([ids.index(r["image_ref"]) for r in rows])
    variants = load(source/"variants.json")
    assert len({v["index_bytes"] for v in variants.values()})==1
    exact = {}
    error = {}
    # Independent double-precision full MaxSim for every inspected relation and action.
    for name in variants:
        vectors = np.fromfile(source/name/"pages.fp16",np.float16).reshape(len(ids),128,128).astype(float)
        if name=="ward128":
            baseline = vectors
        else:
            ai = name.split("_")[-1]
            difference = np.any(vectors!=baseline,axis=-1)
            assert np.all(difference.sum(1)==1)
            np.testing.assert_array_equal(difference.argmax(1),[v["slot"] for v in choices[ai]])
        exact[name] = np.array([(queries[r["card"]].astype(float)@vectors[i].T).max(1).mean()
                                 for i,r in zip(idx,rows)])
        err = float(np.max(abs(exact[name]-scores[name][np.arange(len(rows)),idx]/scores["lengths"])))
        error[name] = err
        assert err<1.e-6
    for j,r in enumerate(rows):
        r["length"] = int(scores["lengths"][j])
        assert r["length"]==len(queries[r["card"]])
    results = {}
    for ai,angle in enumerate([cfg["angle"],cfg["secondary_angle"]]):
        labels = [f"farthest_{ai}",f"diverse_{ai}"]
        values = np.stack([exact[label]-exact["ward128"] for label in labels],axis=1)
        official = np.stack([(scores[label]-scores["ward128"])[np.arange(len(rows)),idx]/scores["lengths"]
                               for label in labels],axis=1)
        for k,r in enumerate(rows):
            r[f"changes_{ai}"] = values[k].tolist()
        variants_out = {}
        for setting in ("raw_questions","filtered_questions","concordant_family","paired_family",
                        "fp32_family","one_per_row_per_role","reviewed_family"):
            groups = defaultdict(lambda:defaultdict(list))
            for j,r in enumerate(rows):
                if setting!="raw_questions" and r["distance"]<=cfg["phash_limit"]:
                    continue
                if setting=="paired_family" and (r["image_ref"] not in paired["eligible"] or
                                                  r["card"] in paired["exclude_on_pair_review"]):
                    continue
                role = r["recorded_role"]
                if setting=="reviewed_family":
                    if r["judgment"] not in ("answerable","absent"):
                        continue
                    role = "positive" if r["judgment"]=="answerable" else "mined"
                elif setting not in ("raw_questions","filtered_questions") and not accepted(r):
                    continue
                group = r["card"] if setting in ("raw_questions","filtered_questions","one_per_row_per_role") else r["family"]
                groups[r["image_ref"]][role,group].append(j)
            per_page = {}
            for alias,bag in sorted(groups.items()):
                who = ids.index(alias)
                fixed = choices[str(ai)][who]["fixed"]
                g = {s:{f for r,f in bag if r==s} for s in ("positive","mined")}
                # Drop potentially leaking families on BOTH sides.
                overlap = g["positive"]&g["mined"]
                names = [[(s,f) for f in sorted(g[s]-overlap)] for s in ("positive","mined")]
                if min(map(len,names))<cfg["min_groups_per_role"]:
                    continue
                arr = official if setting=="fp32_family" else values
                pos,neg = (np.array([arr[bag[k]].mean(0) for k in side]) for side in names)
                val = half_stats(pos,neg,fixed,cfg["tie"])
                if setting==cfg["primary"]:
                    lengths = [int(np.median(scores["lengths"][bag[k]])) for side in names for k in side]
                    val["permutation"] = permutation(pos,neg,lengths,fixed,cfg)
                    val["family_names"] = names
                per_page[alias]=val
            summary = dict(pages=len(per_page),per_page=per_page)
            if per_page:
                keys = ["agreement","tied","signed_transfer","with_noop","evidence","competition","no_edit",
                        "fixed","first","second","uniform","best_held","regret"]
                summary["means"] = {k:float(np.mean([v[k] for v in per_page.values()])) for k in keys}
                summary["positive_transfer"] = sum(v["signed_transfer"]>cfg["tie"] for v in per_page.values())
                if setting==cfg["primary"]:
                    assert set(per_page)==set(paired["eligible"])
                    rng = np.random.default_rng(cfg["seeds"][0])
                    a = np.array([[v["signed_transfer"],v["with_noop"],v["with_noop"]-v["fixed"],
                                  v["signed_transfer"]-v["permutation"]["mean_transfer"]] for v in per_page.values()])
                    draws = rng.integers(0,len(a),size=(cfg["bootstrap_draws"],len(a)))
                    summary["interval_columns"] = ["transfer","with_noop","over_fixed","over_permutation"]
                    summary["descriptive_intervals"] = np.quantile(a[draws].mean(1),[.025,.975],axis=0).tolist()
                    summary["loo"] = ((a.sum(0)-a)/(len(a)-1)).tolist() if len(a)>1 else []
                    summary["permuted_mean"] = float(np.mean([v["permutation"]["mean_transfer"] for v in per_page.values()]))
            variants_out[setting]=summary
        results[str(angle)] = variants_out
    return results,error

def run(source,output):
    output.mkdir(exist_ok=False,parents=True)
    rows,pages = load_pilot()
    paired = load("runs/pilot-checks/mapping.json")
    review = load("runs/pilot-reading/paired.json")
    for r,v in zip(paired["files"],review["files"],strict=True):
        assert r["name"]==v["name"] and digest(Path("runs/pilot-checks")/r["name"])==r["sha256"]
    cfg = load("configs/pilot_direction.json")
    decisions = {}
    for name,subset in [("all",rows),("no_exact",[r for r in rows if not r["same"]]),
                        ("no_near",[r for r in rows if r["distance"]>cfg["phash_limit"]])]:
        decisions[name]={k:Counter(r["judgment"] for r in subset if r["recorded_role"]==k)
                         for k in ("positive","mined")}
    results,errors = panel(source,rows,cfg,{**paired,**review})
    save(output/"relations.json",rows)
    paths = [Path("runs")/f for f in ["pilot-reading/lock.json","pilot-reading/paired.json",
               "pilot-checks/mapping.json","pilot-pixels/summary.json","roles-pilot/manifest.json"]]
    paths += [Path(__file__),Path("src/prepare_pilot_checks.py"),source/"summary.json",output/"relations.json"]
    report = dict(command=sys.argv,counts=decisions,cpu_error=errors,angles=results,
                  hashes={str(p):digest(p) for p in paths})
    save(output/"summary.json",report)
    print(decisions)
    for angle,data in results.items():
        for k,v in data.items():
            m = v.get("means",{})
            print(angle,k,v["pages"],*[round(m.get(t,0),9) for t in ("agreement","signed_transfer","with_noop","fixed")])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.source,args.output)
