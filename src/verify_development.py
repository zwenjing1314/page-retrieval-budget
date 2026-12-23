"""Audit serialized development rankings and diagnose ceiling effects."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from .diagnose_edits import CAL, questions, read_index
from .encode_development import manifests, images
from .encode_economics import save
from .evaluate_development import CACHE, BUDGETS
from .utils.files import digest, load
from .verify_boundary import score_matrix, calibration_mean


def cpu_scores(page, queries, permutation):
    # No page labels or expected hits are available inside this calculation.
    corpus = page.cpu()[permutation].double()
    lengths = [len(q) for q in queries]
    tokens = torch.cat(queries).cpu().double()
    parts = []
    for block in corpus.split(4):
        matches = (block.flatten(0,1) @ tokens.T).view(len(block), block.shape[1], -1)
        peaks = matches.amax(1)
        parts.append(torch.stack([piece.sum(1) for piece in peaks.split(lengths,1)],1))
    return torch.cat(parts).T.numpy()


def one_positive(order, positive):
    r = order.index(positive)+1
    score = {}
    for k in (5,10,100):
        score[f"Recall@{k}"] = float(r<=k)
        if k < 100:
            score[f"nDCG@{k}"] = float(1/np.log2(1+r)) if r<=k else 0.
    return r,score


@torch.inference_mode()
def audit(out, root):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    settings = load(root/"settings.json")
    assert all(digest(Path(p)) == h for p,h in settings["sources"].items())
    enc = load(CACHE/"encoding.json")
    assert settings["protocol_sha256"] == enc["protocol_sha256"]
    assert all(digest(CACHE/n) == h for n,h in enc["sha256"].items())
    source, dev, _ = manifests()
    assert sum(1 for _ in images(source, dev)) == 84
    ids = [r["row"] for r in dev]
    assert ids == load(CACHE/"ids.json")
    labels = np.asarray(ids)
    cal = questions(CAL/"calibration.npz")
    q = questions(CACHE/"queries.npz")
    assert list(q) == list(map(str,ids))
    lengths = np.array([len(t) for t in q.values()])[:,None]
    meta = load(root/"indexes.json")
    summary = load(root/"summary.json")
    assert len(summary["methods"]) == 23
    # Reverse queries and randomly permute pages before independent CPU scoring.
    perm = np.random.default_rng(0).permutation(len(ids))
    raw_scores, cpu, means = {}, {}, {}
    for name, record in meta["indexes"].items():
        k = record["capacity"]
        page = read_index(root,name,ids,k,record)
        assert load(root/name/"layout.json") == dict(shape=[len(ids),k,128],dtype="float16",order="C")
        if name == "full":
            assert np.array_equal(page.cpu().numpy(), np.load(CACHE/"pages.npy").astype(np.float16))
        raw_scores[name] = score_matrix(page,q)
        cpu[name] = cpu_scores(page,list(q.values())[::-1],perm)[::-1]
        assert np.max(abs(cpu[name][:,np.argsort(perm)]-raw_scores[name])) < 1e-4
        if name != "magic":
            means[name] = calibration_mean(page,cal)
    expected = {}
    for k in BUDGETS:
        reduced = means[f"ward{k}"]
        diff = means["full"]-reduced
        expected[f"offset_{k}"] = diff-diff.mean()
        expected[f"compressed_{k}"] = reduced.mean()-reduced
        expected[f"zero_{k}"] = np.zeros(len(ids))
        for seed in (0,1,2):
            idx = np.random.default_rng(seed).permutation(len(ids))
            expected[f"shuffle_{seed}_{k}"] = expected[f"offset_{k}"][idx]
    assert set(meta["bias_sha256"]) == set(expected)
    assert set(summary["methods"]) == set(expected) | set(raw_scores)
    details, orders, entries = {}, {}, {}
    for name, result in summary["methods"].items():
        base = result["base"]
        nbytes = meta["indexes"][base]["index_bytes"]
        bias = np.zeros(len(ids))
        err = 0.
        if name in expected:
            path = root/(name+".fp32")
            assert digest(path) == meta["bias_sha256"][name] and path.stat().st_size == 4*len(ids)
            nbytes += path.stat().st_size
            bias = np.fromfile(path,"<f4").astype(float)
            err = float(np.max(abs(expected[name]-bias)))
            assert err < 1e-6
            if name.startswith("zero"):
                assert np.count_nonzero(bias)==0
        assert result["index_bytes"] == nbytes
        file = root/(name+"-rankings.json")
        assert digest(file) == result["sha256"]
        rows = load(file)
        assert set(rows) == set(q)
        gpu = raw_scores[base] + lengths*bias
        independent = cpu[base] + lengths*bias[perm]
        best = labels[perm][independent.argmax(1)]
        assert np.array_equal(best,labels[gpu.argmax(1)])
        rank = np.argsort(-gpu, kind="stable")
        orders[name] = labels[rank]
        gaps = np.take_along_axis(gpu,rank[:,:2],1)
        delta = gaps[:,0]-gaps[:,1]
        values = []
        for i, pid in enumerate(ids):
            row = rows[str(pid)]
            ranked = orders[name][i].tolist()
            assert ranked == row["order"]
            np.testing.assert_allclose(row["scores"],gpu[i,rank[i]],rtol=0,atol=1e-6)
            pos, score = one_positive(ranked,pid)
            assert pos == row["position"]
            for m,v in score.items():
                assert abs(row["metrics"][m]-v)<1e-12
            values.append(score)
        mean = {m:float(np.mean([s[m] for s in values])) for m in values[0]}
        assert all(abs(mean[m]-v)<1e-12 for m,v in result["mean"].items())
        assert result["first"] == int(np.sum(best==labels))
        entries[name] = np.array([s["nDCG@5"] for s in values])
        details[name] = dict(checked=len(rows), cpu_top1_correct=int(np.sum(best==labels)),
                             max_cpu_abs=float(abs(independent[:,np.argsort(perm)]-gpu).max()),
                             max_bias_abs=err, shifted_top1_correct=int(np.sum(best==np.roll(labels,1))),
                             min_gap=float(delta.min()), median_gap=float(np.median(delta)),
                             smallest_gap_id=ids[delta.argmin()], bias_std=float(bias.std()),
                             same_topic_second=sum(int(dev[i]["topic"]==dev[j]["topic"])
                                                   for i,j in enumerate(rank[:,1])))
    for name, stats in details.items():
        base = summary["methods"][name]["base"]
        stats["second_changed"] = int(sum(orders[name][:,1]!=orders[base][:,1]))
        stats["top5_set_changed"] = sum(set(a[:5])!=set(b[:5]) for a,b in zip(orders[name],orders[base]))
        if name.startswith("zero"):
            assert np.array_equal(orders[name],orders[base])
    tests = []
    for pair, record in summary["contrasts"].items():
        a,b = pair.split("_minus_")
        dif = entries[a]-entries[b]
        assert abs(record["mean"]-dif.mean())<1e-12
        leave = (dif.sum()-max(dif))/(len(ids)-1)
        assert abs(record["without_best"]-leave)<1e-12
        if a=="offset_128":
            tests.append(bool(dif.mean()>0 and leave>0))
    assert len(tests)==2 and all(tests)==summary["numeric_gate"]
    save(out/"audit.json",dict(command=sys.argv, source=digest(Path(__file__)),
         summary_sha256=digest(root/"summary.json"), methods=details, peak_bytes=torch.cuda.max_memory_allocated(),
         total=len(details)*len(ids), passed_gate=all(tests)))
    print(details["ward128"],details["offset_128"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    audit(args.output,args.root)
