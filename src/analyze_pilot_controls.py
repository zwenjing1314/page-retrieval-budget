"""Check sensitivity to explicit organization names and actual paired score reversals."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from .audit_pilot_pixels import save
from .build_merge_blocks import setup
from .build_shared_candidates import CAL,CONFIG,pack,page_record,questions
from .compare_pilot_menu import split_masks
from .prepare_pilot_checks import accepted
from .score_shared_candidates import check
from .utils.files import load,digest


def choose(d,tie):
    if d.max()<=tie:
        return 0
    return int(np.flatnonzero(d>=d.max()-tie)[0])+1


def evaluate(entries,responses,tie,decisions=None):
    grouped = defaultdict(list)
    for row in entries:
        grouped[row["recorded_role"],row["family"]].append(row["card"])
    def groups(role):
        return [grouped[k] for k in sorted(grouped) if k[0]==role]
    training,validation = [],[]
    for groups_for_role in [groups("positive"),groups("mined")]:
        training.append(np.array([np.mean([responses[c]["change"] for c in group],axis=0) for group in groups_for_role]))
        validation.append(groups_for_role)
    p,n = training
    assert min(len(p),len(n))>=2
    actions,records,held = [],[],[]
    for j,(a,b) in enumerate(split_masks(len(p),len(n))):
        pick = choose(p[a].mean(0)-n[b].mean(0),tie) if decisions is None else decisions[j]
        actions.append(pick)
        gain = [s[~mask,pick-1].mean() if pick else 0. for s,mask in [(p,a),(n,b)]]
        records.append([*gain,gain[0]-gain[1]])
        for mask,blocks in zip([a,b],validation):
            for i in np.flatnonzero(~mask):
                for c in blocks[i]:
                    held.append((c,pick))
    assert len(actions)==len(decisions) if decisions is not None else True
    changed = [(c,int(act)) for c,act in held if np.sign(responses[c]["margin"][0])!=np.sign(responses[c]["margin"][act])]
    mean = np.mean(records,axis=0)
    return dict(actions=actions,evidence=float(mean[0]),competitor=float(mean[1]),gap=float(mean[2]),
        questions=len(entries),baseline_errors=sum(responses[r["card"]]["margin"][0]<0 for r in entries),
        possible_repairs=sum(z[0]<0<max(z) for r in entries for z in [responses[r["card"]]["margin"]]),
        possible_losses=sum(min(z)<0<z[0] for r in entries for z in [responses[r["card"]]["margin"]]),
        held_evaluations=len(held),held_flips=len(changed),changed=changed)


@torch.inference_mode()
def run(out,cache,controls):
    setup()
    cfg = load("configs/pilot_direction.json")
    wording = load("configs/pilot_wording.json")
    inputs = [Path(__file__),Path("configs/pilot_wording.json"),Path("src/compare_pilot_menu.py")]
    for f in [cache/"summary.json",cache/"sealed.json",cache/"lock.json",controls/"summary.json",
              controls/"lock.json",Path("runs/pilot-menu/summary.json"),Path("runs/pilot-contrast/summary.json")]:
        rec = load(f)
        check(rec.get("hashes",rec))
        inputs.append(f)
    out.mkdir(exist_ok=False,parents=True)
    menu = load("runs/pilot-menu/responses.json")
    rows = load("runs/pilot-contrast/relations.json")
    checked = load("runs/pilot-reading/paired.json")
    base = load("runs/pilot-menu/summary.json")["angles"]
    ids = load(cache/"ward128/ids.json")
    x = torch.from_numpy(np.load(cache/"pages.npy")).cuda()
    ward = np.fromfile(cache/"ward128/pages.fp16",np.float16).reshape(-1,128,128).astype(float)
    with np.load(cache/"queries.npz") as z:
        qs = {k:z[k].astype(float) for k in z.files}
    with np.load(controls/"wording.npz") as z:
        qs.update({k:z[k].astype(float) for k in z.files})
    with np.load(controls/"other_ward.npz") as z:
        other = {int(k):z[k].astype(float) for k in z.files}
    all_reports,details = {},{}
    tokens,weights = pack(questions(CAL/"calibration.npz"))
    for ai,angle in enumerate(load(CONFIG)["angles"]):
        key = str(angle)
        all_reports[key] = report = {}
        details[key] = store = {}
        for alias in base[key]["pages"]:
            i = ids.index(alias)
            entries = [r for r in rows if r["image_ref"]==alias and accepted(r) and r["distance"]>cfg["phash_limit"]]
            focal = alias==wording["alias"]
            if focal:
                assert {r["card"] for r in entries}==set(wording["pairs"])
            proposals = page_record(x[i],torch.from_numpy(ward[i]).cuda().float(),load(CONFIG),i,tokens,weights,np.zeros(5))
            selected = proposals["menus"][ai][cfg["policy"]]-1
            candidates = np.tile(ward[i],(17,1,1))
            candidates[np.arange(1,17),proposals["slots"][selected]] = proposals["vectors"][ai,selected]
            report[alias],store[alias] = {},{}
            for setting in (["original","explicit","implicit"] if focal else ["original"]):
                response = {}
                for row in entries:
                    card = row["card"]
                    q = qs[card if setting=="original" else card+"_"+setting]
                    score = (q@candidates.transpose(0,2,1)).max(2).sum(1)
                    pos = row["pos"]==row["target"]
                    opponent = other[row["neg"] if pos else row["pos"]]
                    rival = (q@opponent.T).max(1).sum()
                    margin = (score-rival)*(1 if pos else -1)
                    change = (score[1:]-score[0])/len(q)
                    if setting=="original":
                        np.testing.assert_allclose(change,menu[key][i]["responses"][card],rtol=0,atol=1e-12)
                    response[card] = dict(length=len(q),change=change.tolist(),margin=margin.tolist())
                store[alias][setting]=response
                value = evaluate(entries,response,cfg["tie"])
                if setting=="original":
                    np.testing.assert_allclose(value["gap"],base[key]["pages"][alias]["menu"],rtol=0,atol=1e-12)
                    locked = value["actions"]
                else:
                    value["original_actions"] = evaluate(entries,response,cfg["tie"],locked)
                report[alias][setting]=value
                strict = [r for r in entries if r["card"] not in checked["exclude_on_pair_review"]]
                if min(len({r["family"] for r in strict if r["recorded_role"]==s}) for s in ("positive","mined"))>=2:
                    value["paired"] = evaluate(strict,response,cfg["tie"])
                print(key,alias,setting,round(value["gap"],7),value["baseline_errors"],value["possible_repairs"],
                      value["possible_losses"],value["held_flips"],flush=True)
    save(out/"margins.json",details)
    inputs.append(out/"margins.json")
    save(out/"summary.json",dict(command=sys.argv,angles=all_reports,hashes={str(f):digest(f) for f in inputs}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("output","cache","controls"):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    run(args.output,args.cache,args.controls)
