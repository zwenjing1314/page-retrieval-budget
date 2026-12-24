"""Secondary diagnostic: keep the chosen cluster and vary only its two directions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .analyze_shared_actions import ndcg, bootstrap, aggregate, interval
from .build_angular_probes import write
from .build_shared_candidates import CONFIG, ROOT, FOLDERS, record
from .build_merge_blocks import setup
from .diagnose_edits import questions
from .encode_economics import save, sync_clock
from .score_shared_candidates import scan, check
from .utils.files import load, digest


def alternatives(menu, picked, slots, seeds):
    rows = np.arange(len(menu))
    assert (picked>0).all() and np.all((menu==picked[:,None]).sum(1)==1)
    slot = slots[rows,picked-1]
    same = slots[rows[:,None],menu-1]==slot[:,None]
    assert np.all(same.sum(1)==2)
    pair = menu[same].reshape(-1,2)
    assert np.all(pair[:,0]!=pair[:,1])
    choices = dict(farthest=pair[:,0],diverse=pair[:,1],
                   alternate=np.where(pair[:,0]==picked,pair[:,1],pair[:,0]))
    for seed in seeds:
        choices[f"random_{seed}"] = pair[rows,np.random.default_rng(seed).integers(0,2,len(rows))]
    assert all(np.all(slots[rows,c-1]==slot) for c in choices.values())
    return choices


def construct(source,out,cfg):
    check(load(source/"lock.json")["hashes"])
    check(load(source/"sealed.json"))
    out.mkdir(parents=True,exist_ok=False)
    record(out/"lock.json",[Path(__file__),CONFIG,source/"sealed.json",Path("src/build_angular_probes.py"),
                            Path("src/analyze_shared_actions.py"),Path("src/score_shared_candidates.py")])
    files = [out/"lock.json"]
    for name in cfg["sources"]:
        folder = out/name
        folder.mkdir()
        origin = FOLDERS[name]/"ward128"
        ward = np.fromfile(origin/"pages.fp16",np.float16).reshape(-1,128,128)
        check({source/name/"table.npz":load(source/name/"manifest.json")["table"]})
        with np.load(source/name/"table.npz") as z:
            table = dict(z)
        choices, policies = {}, {}
        for ai,angle in enumerate(cfg["angles"]):
            picked = table[f"decision_span_{ai}"]
            options = alternatives(table["menu_span"][:,ai],picked,table["slots"],cfg["seeds"])
            for label,c in options.items():
                key = f"{ai}_{label}"
                choices[key] = c
                policies[key] = write(folder/key,origin,ward,table["slots"],table["vectors"][:,ai],c)
        np.savez_compressed(folder/"choices.npz",**choices)
        save(folder/"manifest.json",dict(exploratory=True,policies=policies))
        files.extend([folder/"choices.npz",folder/"manifest.json"])
    save(out/"sealed.json",{str(f):digest(f) for f in files})


def evaluate(source,scored,analysis,out,cfg,name):
    ref = FOLDERS[name]/"ward128"
    folder = out/name
    manifest = load(folder/"manifest.json")
    queries = questions(ROOT/(name+"-embeddings")/"queries.npz")
    with np.load(folder/"choices.npz") as z:
        choices = dict(z)
    with np.load(scored/name/"scores.npz") as z:
        scores = dict(z)
    with np.load(analysis/name/"results.npz") as z:
        results = dict(z)
    truth,groups,base = (scores[k] for k in ("truth","group","ward128"))
    np.testing.assert_array_equal(list(queries),scores["keys"])
    prior = ndcg(np.argsort(-base,kind="stable"),truth)
    draw = bootstrap(groups,cfg["bootstrap"])
    rows = np.arange(len(prior))[:,None]
    pages = np.arange(base.shape[1])
    changes = np.load(scored/name/"changes.npy",mmap_mode="r")
    with np.load(source/name/"table.npz") as z:
        table = dict(z)
    arrays = dict(keys=scores["keys"],groups=groups)
    summary = {}
    for ai,angle in enumerate(cfg["angles"]):
        summary[str(angle)] = current = dict(indices={})
        picked = table[f"decision_span_{ai}"]
        prev = results[f"query_deploy_span_{ai}"][:,1]
        random = []
        for key,spec in manifest["policies"].items():
            if not key.startswith(f"{ai}_"):
                continue
            label = key.split("_",1)[1]
            path = folder/key
            assert digest(path/"pages.fp16")==spec["sha256"]
            assert all(digest(ref/k)==digest(path/k) for k in ("ids.json","layout.json"))
            assert sum(f.stat().st_size for f in path.iterdir())==spec["bytes"]
            index = torch.from_numpy(np.fromfile(path/"pages.fp16",np.float16).reshape(-1,128,128)).cuda().float()
            start = sync_clock()
            actual = scan(list(queries.values()),index)
            seconds = sync_clock()-start
            order = np.argsort(-actual,kind="stable")
            approx = base+changes[ai][:,pages,choices[key]]
            err = float(np.abs(approx-actual).max())
            assert err < cfg["precision"]
            np.testing.assert_array_equal(np.argsort(-approx,kind="stable")[:,:5],order[:,:5])
            gain = ndcg(order,truth)
            delta = aggregate(gain-prior,groups)
            paired = aggregate(gain-prior-prev,groups)
            recall = [float((truth[rows,order[:,:k]].sum(1)/truth.sum(1)).mean()) for k in (5,10,100)]
            current["indices"][label] = dict(ndcg=float(gain.mean()),delta=float(delta.mean()),
                ci=interval(draw@delta),relative=float(paired.mean()),paired_ci=interval(draw@paired),
                recall=recall,seconds=seconds,err=err,agree=int((choices[key]==picked).sum()),
                better=int((delta>1e-12).sum()),worse=int((delta< -1e-12).sum()))
            if label.startswith("random"):
                random.append(delta)
            arrays[key+"_top100"] = order[:,:100].astype(np.int16)
            arrays[key+"_gain"] = gain
            arrays[key+"_scores"] = actual
        assert len(random)==len(cfg["seeds"])
        means = np.mean(random,axis=1)
        current["random_mean"] = float(means.mean())
        current["random_sd"] = float(means.std(ddof=1))
        current["random_vs_fixed_ci"] = interval(draw@(np.mean(random,axis=0)-aggregate(prev,groups)))
        # Full label information used only here, after every deployment variant was frozen.
        local = np.zeros((len(pages),table["slots"].shape[1]+1))
        assert np.ptp(np.bincount(groups))==0
        for i,p,k,v in results[f"nonzero_{ai}"]:
            local[int(p),int(k)] += v/len(prior)
        other = choices[f"{ai}_alternate"]
        one,two = local[pages,picked],local[pages,other]
        fixed = np.maximum(one,two)
        current["local_diagnostic"] = dict(both_bad=int((fixed< -1e-12).sum()),
             both_good=int((np.minimum(one,two)>1e-12).sum()),
             opposite=int(((one*two<0)&(abs(one)>1e-12)&(abs(two)>1e-12)).sum()),
             indistinguishable=int((abs(one-two)<1e-12).sum()),
             original_better=int((one-two>1e-12).sum()),other_better=int((two-one>1e-12).sum()),
             expected_random=float(((one+two)/2).sum()),forced_best=float(fixed.sum()),
             best_with_veto=float(fixed.clip(min=0).sum()))
        print(name,angle,[(k,round(v["delta"],6)) for k,v in current["indices"].items()],
              current["local_diagnostic"],flush=True)
    np.savez_compressed(folder/"results.npz",**arrays)
    save(folder/"summary.json",dict(angles=summary,sha256=digest(folder/"results.npz")))


@torch.inference_mode()
def main(mode,source,scored,analysis,output):
    setup()
    cfg = load(CONFIG)
    if mode=="build":
        construct(source,output,cfg)
        return
    check(load(output/"sealed.json"))
    check(load(output/"lock.json")["hashes"])
    check(load(scored/"lock.json")["hashes"])
    check(load(analysis/"lock.json")["hashes"])
    files = [output/"sealed.json",scored/"lock.json",analysis/"lock.json"]
    for name in cfg["sources"]:
        for folder,record_name,targets in [(source,"manifest",{"table.npz":"table"}),
                      (scored,"summary",{"scores.npz":"scores","changes.npy":"changes"}),
                      (analysis,"summary",{"results.npz":"results_sha256"})]:
            f = folder/name/(record_name+".json")
            files.append(f)
            check({folder/name/k:load(f)[v] for k,v in targets.items()})
    record(output/"evaluation.json",files)
    for name in cfg["sources"]:
        evaluate(source,scored,analysis,output,cfg,name)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["build","score"])
    for param in ("source","scored","analysis","output"):
        parser.add_argument(param,type=Path)
    main(**vars(parser.parse_args()))
