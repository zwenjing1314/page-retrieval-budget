"""Post-hoc matched menus and comparison to the unchanged Ward page on the fixed pilot."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from .analyze_pilot_directions import partitions,half_stats
from .audit_pilot_pixels import save
from .build_merge_blocks import setup
from .build_shared_candidates import CAL, CONFIG, page_record, pack, questions
from .prepare_pilot_checks import accepted
from .score_shared_candidates import check
from .utils.files import load,digest


def split_masks(n,m):
    a,b = partitions(n),partitions(m)
    for p in a:
        for r in b:
            for u in [p,1-p]:
                for v in [r,1-r]:
                    yield u.astype(bool),v.astype(bool)


def test_panel(p,n,selected,tie):
    # Explicit enumeration independent of the vectorized two-action routine.
    folds = []
    assert p.shape[1]==n.shape[1]==16
    for a,b in split_masks(len(p),len(n)):
        fit = p[a].mean(0)-n[b].mean(0)
        held = p[~a].mean(0)-n[~b].mean(0)
        mean = held[selected].mean()
        spread = abs(held[selected[0]]-held[selected[1]])/2
        assert abs(mean+spread-held[selected].max())<1e-12
        record = dict(common=float(mean),half_gap=float(spread),
                      best_pair=float(max(0,mean+spread)),best_menu=float(max(0,held.max())),
                      both_worse=float(mean+spread < -tie))
        for name,candidates in [("pair",selected),("menu",list(range(16)))]:
            scores = fit[candidates]
            action = candidates[np.flatnonzero(scores>=scores.max()-tie)[0]]
            record[name] = float(held[action]) if scores.max()>tie else 0.
            record[name+"_edit"] = float(scores.max()>tie)
        folds.append(record)
    stats = {k:float(np.mean([s[k] for s in folds])) for k in folds[0]}
    assert stats["best_menu"]+1e-12>=stats["best_pair"]
    assert stats["best_menu"]+1e-12>=stats["menu"]
    assert stats["best_pair"]+1e-12>=stats["pair"]
    values = half_stats(p[:,selected],n[:,selected],0,tie)
    assert abs(stats["pair"]-values["with_noop"])<1e-12
    return stats


def compare(rows,menus,ward,queries,info,cfg,ai,base):
    results = {}
    all_pages = []
    for i,(alias,entry) in enumerate(menus.items()):
        rec = info[str(ai)][i]
        batch = [r for r in rows if r["image_ref"]==alias]
        menu = entry["menus"][ai][cfg["policy"]]-1
        slots = entry["slots"][menu]
        members = entry["members"][menu]
        picked = np.where(slots==rec["slot"])[0]
        assert list(members[picked])==rec["members"]
        np.testing.assert_allclose(entry["importance"][ai,menu[picked]],rec["importance"],atol=1e-10,rtol=0)
        # Materialize all 16 pages and evaluate each real rounded candidate directly.
        pool = np.tile(ward[i],(16,1,1))
        pool[np.arange(16),slots] = entry["vectors"][ai,menu]
        current = {}
        for r in batch:
            q = queries[r["card"]]
            score = (q@pool.transpose(0,2,1)).max(2)
            before = (q@ward[i].T).max(1)
            vector = (score-before).mean(1)
            np.testing.assert_allclose(vector[picked],r[f"changes_{ai}"],atol=1e-12,rtol=0)
            current[r["card"]] = vector
        response = np.stack(list(current.values()))
        observed = np.max(np.abs(response),axis=0)>cfg["tie"]
        result = dict(id=alias,selected=picked.tolist(),active_actions=int(observed.sum()),
                      pair_responds=bool(observed[picked].any()),menu_responds=bool(observed.any()),
                      slots=slots.tolist(),members=members.tolist(),responses={k:v.tolist() for k,v in current.items()})
        all_pages.append(result)
        if alias not in base["per_page"]:
            continue
        record = {}
        qualified = [r for r in batch if accepted(r) and r["distance"]>cfg["phash_limit"]]
        for role in ("positive","mined"):
            groups = defaultdict(list)
            for r in qualified:
                if r["recorded_role"]==role:
                    groups[r["family"]].append(current[r["card"]])
            record[role] = np.array([np.mean(groups[k],axis=0) for k in sorted(groups)])
        stats = test_panel(record["positive"],record["mined"],picked,cfg["tie"])
        np.testing.assert_allclose(stats["pair"],base["per_page"][alias]["with_noop"],atol=1e-12,rtol=0)
        results[alias]=stats
    assert set(results)==set(base["per_page"])
    ref = [r for r in all_pages if r["id"] in results]
    return dict(pages=results,means={k:float(np.mean([v[k] for v in results.values()])) for k in next(iter(results.values()))},
                pilot_pair=sum(r["pair_responds"] for r in all_pages),pilot_menu=sum(r["menu_responds"] for r in all_pages),
                primary_pair=sum(r["pair_responds"] for r in ref),primary_menu=sum(r["menu_responds"] for r in ref)),all_pages


@torch.inference_mode()
def run(source,analysis,output):
    setup()
    check(load(source/"sealed.json"))
    check(load(source/"lock.json")["hashes"])
    check(load(source/"summary.json")["hashes"])
    check(load(analysis/"summary.json")["hashes"])
    output.mkdir(parents=True,exist_ok=False)
    cfg = load("configs/pilot_direction.json")
    shared = load(CONFIG)
    ids = load(source/"ward128/ids.json")
    ward = np.fromfile(source/"ward128/pages.fp16",np.float16).reshape(len(ids),128,128).astype(float)
    features = torch.from_numpy(np.load(source/"pages.npy")).cuda()
    ref = questions(CAL/"calibration.npz")
    tokens,weights = pack(ref)
    menus = {alias:page_record(features[i],torch.from_numpy(ward[i]).cuda().float(),shared,
                       i,tokens,weights,np.zeros(5)) for i,alias in enumerate(ids)}
    with np.load(source/"queries.npz") as z:
        queries = {key:z[key].astype(float) for key in z.files}
    info = load(source/"choices.json")
    rows = load(analysis/"relations.json")
    results,details = {},{}
    for ai,a in enumerate(shared["angles"]):
        base = load(analysis/"summary.json")["angles"][str(a)][cfg["primary"]]
        results[str(a)],details[str(a)] = compare(rows,menus,ward,queries,info,cfg,ai,base)
        print(a,results[str(a)]["means"],flush=True)
    save(output/"responses.json",details)
    paths = [Path(__file__),source/"summary.json",analysis/"summary.json",output/"responses.json"]
    save(output/"summary.json",dict(command=sys.argv,angles=results,diagnostic_only=True,
         hashes={str(p):digest(p) for p in paths}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","analysis","output"):
        parser.add_argument(name,type=Path)
    arg = parser.parse_args()
    run(arg.source,arg.analysis,arg.output)
