"""Post-hoc nested action sets. Never export a label-dependent page index."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .analyze_shared_actions import ndcg, aggregate
from .build_shared_candidates import CONFIG, ROOT, FOLDERS, record
from .build_merge_blocks import setup
from .diagnose_edits import questions
from .encode_economics import save
from .score_shared_candidates import scan, check
from .utils.files import load, digest


def nested_actions(mean, menu, picked, slots, tie):
    """Zero is the original page. Missing selections cannot change within a chosen slot."""
    rows = np.arange(len(menu))
    assert np.all((picked == 0) | (menu == picked[:, None]).any(1))
    ids = np.sort(np.column_stack((np.zeros(len(rows), dtype=int), menu)), axis=1)
    slot_ids = np.column_stack((np.full(len(rows), -1, dtype=int), slots))
    same = slot_ids[rows[:, None], ids] == slot_ids[rows, picked][:, None]
    within = np.where(same, ids, 0)
    def choose(choices):
        scores = mean[rows[:, None], choices]
        best = scores.max(1)
        return choices[rows, (scores >= best[:, None]-tie).argmax(1)]
    actions = dict(fixed=picked,
                   veto=np.where(mean[rows, picked] < -tie, 0, picked),
                   positive_only=np.where(mean[rows, picked] > tie, picked, 0),
                   same_slot=choose(within), all_slots=choose(ids))
    values = np.column_stack([mean[rows, a] for a in actions.values()])
    assert np.all(np.diff(values, axis=1) >= -tie)
    return actions, values


def analyze(name, source, scored, analysis, output, cfg):
    check({source/"table.npz":load(source/"manifest.json")["table"],
           scored/"scores.npz":load(scored/"summary.json")["scores"],
           analysis/"results.npz":load(analysis/"summary.json")["results_sha256"]})
    with np.load(source/"table.npz") as z:
        table = dict(z)
    with np.load(scored/"scores.npz") as z:
        truth, groups, keys, ward = (z[k] for k in ["truth","group","keys","ward128"])
    with np.load(analysis/"results.npz") as z:
        results = dict(z)
    original = np.fromfile(FOLDERS[name]/"ward128/pages.fp16",np.float16).reshape(-1,128,128)
    queries = questions(ROOT/(name+"-embeddings")/"queries.npz")
    np.testing.assert_array_equal(list(queries),keys)
    top = np.argsort(-ward,kind="stable")
    prior = ndcg(top, truth)
    arrays = dict(keys=keys,groups=groups)
    summary = dict(diagnostic_only=True, stages=["fixed","veto","positive_only","same_slot","all_slots"],
                   decomposition=["harm","direction_in_chosen_slot","other_slots_or_enable"], angles={})
    counts = np.bincount(groups)
    for ai,angle in enumerate(cfg["angles"]):
        summary["angles"][str(angle)] = details = {}
        width = table["slots"].shape[1]
        local = np.zeros((len(original),width+1))
        for i,p,k,gain in results[f"nonzero_{ai}"]:
            local[int(p),int(k)] += gain/(len(counts)*counts[groups[int(i)]])
        for scheme in cfg["matched_random"]:
            key = f"{scheme}_{ai}"
            picked = table["decision_"+key]
            actions, values = nested_actions(local,table["menu_"+scheme][:,ai],picked,table["slots"],
                                              cfg["utility_tie"])
            np.testing.assert_array_equal(actions["all_slots"],results["choices_oracle_"+key])
            arrays[key+"_local"] = values
            stages = {}
            for stage, choice in actions.items():
                enabled = np.flatnonzero(choice)
                edited = original.copy()
                sel = choice[enabled]-1
                edited[enabled,table["slots"][enabled,sel]] = table["vectors"][enabled,ai,sel]
                scores = scan(list(queries.values()),torch.from_numpy(edited).cuda().float())
                order = np.argsort(-scores,kind="stable")
                diff = ndcg(order,truth)-prior
                before = truth[np.arange(len(truth))[:,None],top[:,:5]].sum(1)
                after = truth[np.arange(len(truth))[:,None],order[:,:5]].sum(1)
                change = aggregate(diff,groups)
                if stage in ("fixed","all_slots"):
                    ref = "deploy_" if stage=="fixed" else "oracle_"
                    np.testing.assert_array_equal(order[:,:100],results["top_"+ref+key])
                arrays[key+"_"+stage+"_choice"] = choice
                arrays[key+"_"+stage+"_delta"] = diff
                arrays[key+"_"+stage+"_top5"] = order[:,:5]
                stages[stage] = dict(changed=len(enabled),local=float(local[np.arange(len(choice)),choice].sum()),
                    joint=float(change.mean()),improved=int((change>1e-12).sum()),worse=int((change< -1e-12).sum()),
                    net_positives=int((after-before).sum()), without_best=float((change.sum()-change.max())/(len(change)-1)))
            parts = np.diff(values[:,[0,2,3,4]],axis=1)
            details[scheme] = dict(stages=stages, losses=parts.sum(0).tolist(),
                affected=(parts>cfg["utility_tie"]).sum(0).tolist())
            print(name,key,parts.sum(0),[round(t["joint"],6) for t in stages.values()],flush=True)
    np.savez_compressed(output/"diagnostics.npz",**arrays)
    summary["sha256"] = digest(output/"diagnostics.npz")
    save(output/"summary.json",summary)


@torch.inference_mode()
def run(out, source, scores, analysis):
    setup()
    cfg = load(CONFIG)
    check(load(source/"lock.json")["hashes"])
    check(load(scores/"lock.json")["hashes"])
    check(load(analysis/"lock.json")["hashes"])
    inputs = [Path(__file__),CONFIG,source/"sealed.json",scores/"lock.json",analysis/"lock.json"]
    for name in cfg["sources"]:
        inputs += [analysis/name/"summary.json",scores/name/"summary.json",source/name/"manifest.json"]
    out.mkdir(exist_ok=False,parents=True)
    record(out/"lock.json",inputs)
    for name in cfg["sources"]:
        (out/name).mkdir()
        analyze(name,source/name,scores/name,analysis/name,out/name,cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("output","source","scores","analysis"):
        parser.add_argument(param,type=Path)
    args = parser.parse_args()
    run(args.output,args.source,args.scores,args.analysis)
