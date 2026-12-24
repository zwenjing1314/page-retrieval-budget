"""Exact mean nDCG for independent fair choices between two representatives per page."""
import argparse
from itertools import product
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

from .utils.files import digest, load
from .audit_shared_results import binary_ndcg5


def expected_ndcg(first, second, truth):
    # Page indices are the tie-breaking IDs. All questions share each page's draw.
    grid = np.stack((first,second))
    pages = np.arange(len(first))
    z = 1/np.log2(np.arange(2.,7.))
    assert truth.any() and np.isfinite(grid).all()
    value = 0.
    for p in np.flatnonzero(truth):
        for score in grid[:,p]:
            above = (grid>score) | ((grid==score) & (pages<p))
            above[:,p] = False
            fixed = int(np.count_nonzero(above[0] & above[1]))
            if fixed>=5:
                continue
            noisy = int(np.count_nonzero(above[0] ^ above[1]))
            value += .5*sum(z[fixed+j]*(comb(noisy,j)/(2**noisy))
                            for j in range(min(5-fixed,noisy+1)))
    return value/z[:min(5,int(truth.sum()))].sum()


def brute_check():
    rng = np.random.default_rng(121)
    for _ in range(20):
        first,second = rng.integers(0,4,(2,8)).astype(float)
        truth = rng.random(8)>.55
        truth[0] = True
        exact = expected_ndcg(first,second,truth)
        values = [binary_ndcg5(np.argsort(-np.where(mask,first,second),kind="stable"),truth)
                  for mask in product([False,True],repeat=len(first))]
        np.testing.assert_allclose(exact,np.mean(values),rtol=0,atol=1e-12)


def run(source,scored,analysis,output):
    brute_check()
    cfgfile = Path("configs/shared_actions.json")
    cfg = load(cfgfile)
    output.mkdir(exist_ok=False,parents=True)
    inputs = [Path(__file__),cfgfile,Path("src/audit_shared_results.py"),source/"sealed.json",
              source/"evaluation.json"]
    for path,expected in load(source/"sealed.json").items():
        assert digest(Path(path))==expected
    arrays = {}
    report = dict(command=sys.argv,brute_force_cases=20,sources={})
    for name in cfg["sources"]:
        saved = source/name
        for f,b in [(saved/"results.npz",load(saved/"summary.json")["sha256"]),
                    (scored/name/"scores.npz",load(scored/name/"summary.json")["scores"]),
                    (analysis/name/"results.npz",load(analysis/name/"summary.json")["results_sha256"])]:
            assert digest(f)==b
            inputs.append(f)
        with np.load(saved/"results.npz") as z:
            scores = dict(z)
        with np.load(saved/"choices.npz") as z:
            choices = dict(z)
        with np.load(scored/name/"scores.npz") as z:
            truth,groups = z["truth"],z["group"]
        with np.load(analysis/name/"results.npz") as z:
            base = z["query_ward128"][:,0]
            controls = [z[f"query_deploy_span_{ai}"][:,0] for ai in range(2)]
        report["sources"][name] = result = {}
        arrays[name+"_keys"] = scores["keys"]
        arrays[name+"_groups"] = groups
        for ai,angle in enumerate(cfg["angles"]):
            a,b = (scores[f"{ai}_{label}_scores"] for label in ("farthest","diverse"))
            for key,v in choices.items():
                if not key.startswith(f"{ai}_"):
                    continue
                spec = load(saved/"manifest.json")["policies"][key]
                assert digest(saved/key/"pages.fp16")==spec["sha256"]
                mask = v==choices[f"{ai}_farthest"]
                assert np.all(mask | (v==choices[f"{ai}_diverse"]))
                actual = scores[key+"_scores"]
                np.testing.assert_array_equal(np.where(mask,a,b),actual)
                order = np.argsort(-actual,kind="stable")
                np.testing.assert_array_equal(order[:,:100],scores[key+"_top100"])
                check = [binary_ndcg5(row,t) for row,t in zip(order,truth)]
                np.testing.assert_allclose(check,scores[key+"_gain"],rtol=0,atol=1e-12)
            exact = np.array([expected_ndcg(u,v,t) for u,v,t in zip(a,b,truth)])
            arrays[f"{name}_{ai}_expected"] = exact
            differences = np.array([(controls[ai]-exact)[groups==g].mean() for g in np.unique(groups)])
            assert np.ptp(np.unique(groups,return_counts=True)[1])==0
            rng = np.random.default_rng(cfg["bootstrap"]["seed"])
            draws = rng.choice(differences,(cfg["bootstrap"]["draws"],len(differences)))
            result[str(angle)] = dict(expected=float(exact.mean()),delta=float((exact-base).mean()),
                   fixed_minus_expected=float(differences.mean()),
                   paired_interval=np.quantile(draws.mean(1),[.025,.975]).tolist())
            print(name,angle,result[str(angle)])
    np.savez_compressed(output/"per_query.npz",**arrays)
    report["hashes"] = {str(p):digest(p) for p in inputs+[output/"per_query.npz"]}
    with (output/"summary.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source","scored","analysis","output"):
        parser.add_argument(k,type=Path)
    run(**vars(parser.parse_args()))
