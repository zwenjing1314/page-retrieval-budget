"""Separate raw peak interactions, rank changes, and query-blind decisions."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .build_merge_blocks import setup, CONFIG, FIXED
from .compression.merge_blocks import searches, materialize
from .diagnose_edits import CACHE, ROOT, questions
from .encode_economics import save
from .evaluation.ranking import paired
from .scoring import maxsim
from .utils.files import digest, load


def loss_terms(details, r):
    first, second, third, w = details.T
    one = np.maximum(first-np.maximum(w,second),0.)
    two = np.maximum(second-w,0.)
    many = np.maximum(third-w,0.)
    high = np.maximum(w-first,0.)
    best, backup = np.sort(r, axis=1)[:, -2:].T[::-1]
    repair = np.maximum(np.minimum(second,best)-w,0.)
    repeat = np.maximum(backup-w,0.)
    np.testing.assert_allclose(one+two-high, first-w, rtol=0, atol=1e-12)
    assert (repeat <= repair).all() and (repair <= two).all()
    return np.stack([one,two,many,high,repair,repeat], axis=1)


def interaction(a0,a1,b0,b1,c):
    overlap = np.minimum(np.maximum(a0,a1),np.maximum(b0,b1)) - np.maximum(c,np.maximum(np.minimum(a0,a1),np.minimum(b0,b1)))
    return np.sign((a0-a1)*(b0-b1))*np.maximum(overlap,0.)


def four_cells(local, details, ref, scores, m, eps):
    c, a, b, r = local[:,0], *np.split(local[:,1:],3,axis=1)
    w = details[:,3]
    assert np.array_equal(np.maximum(c,a.max(1)),w)
    terms = loss_terms(details, r)
    left, right = np.array(list(combinations(range(m),2))).T
    q, n = ref["order"].shape
    start = ref["starts"]
    cut = np.concatenate([np.arange(start[i], start[i+1], (start[i+1]-start[i])//n) for i in range(q)])
    def total(x):
        return np.add.reduceat(x,cut,axis=0).reshape(q,n,-1)
    matrices = []
    for other in [a,b]:
        j, down, up, mixed = [], [], [], []
        for l,h in zip(left,right):
            outside = np.maximum(c,np.delete(other,[l,h],axis=1).max(1))
            val = interaction(a[:,l],b[:,l],a[:,h],b[:,h],outside)
            def peak(x,y):
                return np.maximum(np.maximum(x[:,l], y[:,h]),outside)
            direct = peak(a,b)+peak(b,a)-peak(a,a)-peak(b,b)
            assert np.max(np.abs(direct-val)) < 1e-12
            if other is a:
                recovered = np.maximum(np.minimum(r[:,l],r[:,h])-w,0)
                assert np.all(recovered <= np.maximum(val,0))
            j.append(val)
            down.append(np.where((a[:,l]>b[:,l]) & (a[:,h]>b[:,h]),val,0.))
            up.append(np.where((a[:,l]<b[:,l]) & (a[:,h]<b[:,h]),val,0.))
            mixed.append(np.minimum(val,0.))
        pieces = [total(np.stack(v,1)) for v in [j,down,up,mixed]]
        assert np.max(np.abs(pieces[0]-sum(pieces[1:]))) < 1e-10
        matrices.append(pieces)
    x,y = 1 << left, 1 << right
    top = scores[ref["order"],:,np.arange(q)[:,None]]
    for idx,mat in enumerate(matrices):
        z = 0*x if not idx else (1<<m)-1-x-y
        actual = top[:,:,z+x]+top[:,:,z+y]-top[:,:,z]-top[:,:,z+x+y]
        assert np.max(np.abs(mat[0]-actual)) < 1e-9
    j, down, up, mixed = matrices[0]
    numerics = dict(page_actions=j.size, nonzero=int((abs(j)>eps).sum()),
                    backup=int((down>eps).sum()), duplicate=int((up>eps).sum()),
                    opposing=int((mixed < -eps).sum()),
                    changed_background=int((abs(j-matrices[1][0])>eps).sum()),
                    queries_with_backup=int(np.any(down>eps,axis=(1,2)).sum()))
    return terms,total(terms), top, x, y, j, down, up, numerics


def pairs(ref, truth):
    order = ref["order"]
    left = np.repeat(np.arange(5),5)
    right = np.tile(np.arange(5,10),5)
    p,r = order[:,left],order[:,right]
    qi = np.arange(len(order))[:,None]
    valid = truth[qi,p] & ~truth[qi,r]
    full = ref["full"][qi,p]-ref["full"][qi,r]
    ward = ref["ward128"][qi,p]-ref["ward128"][qi,r]
    changed = (ward<0) | ((ward==0)&(p>r))
    assert (valid.sum(),changed.sum(),(valid&changed).sum()) == (1558,661,126)
    weight = valid / np.maximum(valid.sum(1,keepdims=True),1)
    signs = np.zeros(truth.shape,dtype=float)
    np.add.at(signs,(qi,p),weight)
    np.add.at(signs,(qi,r),-weight)
    return left,right,p,r,valid,full,ward,signs


def pair_stats(ref, truth, intents, eps, arrays):
    terms, page, top, x,y, j,down,up, counts = arrays
    l,h,p,r,valid,full,ward,signs = pairs(ref,truth)
    old = valid & (ward < -eps) & (full > eps)
    gap = page[:,l] - page[:,h]
    assert abs((gap[:,:,0]+gap[:,:,1]-gap[:,:,3]-(full-ward))).max() < 2*eps
    def summarize(test):
        return dict(pairs=int(test.sum()), queries=int(test.any(1).sum()),
                    intents=int(len(np.unique(intents[test.any(1)]))))
    summary = dict(previous=summarize(old), sensitive=summarize(old & (ward+gap[:,:,1]>eps)),
                   eligible_queries=int(np.any(valid,axis=1).sum()),
                   opportunity=summarize(valid & (ward>eps)), full_near=int((valid & (abs(full)<=eps)).sum()))
    result = dict(valid=valid,old=old,p=p,r=r,ward=ward,full=full,terms_gap=gap)
    for side,indices,direction in [("positive",l,1),("competitor",h,-1)]:
        M = ward[:,:,None]
        scores = top[:,indices]
        # Frozen competitor. Only one page is changed.
        def margin(state):
            return M+direction*(scores[:,:,state]-scores[:,:,:1])
        a,b,both = margin(x),margin(y),margin(x+y)
        add = a+b-M
        assert abs((add-both)-direction*j[:,indices]).max()<1e-9
        # Opposite-page edits have additive raw margins by construction.
        single_pos = top[:,l][:,:,x]-top[:,l,:1]
        single_neg = top[:,h][:,:,y]-top[:,h,:1]
        assert abs((M+single_pos)+(M-single_neg)-M-(M+single_pos-single_neg)).max()<1e-10
        loss = lambda z: np.logaddexp(0.,-z)
        curv = loss(add)-loss(a)-loss(b)+loss(M)
        delta = loss(both)-loss(a)-loss(b)+loss(M)
        assert np.max(np.abs(delta-(loss(both)-loss(add))-curv))<1e-12
        good = valid[:,:,None] & (M>eps) & (a>eps) & (b>eps) & (add>eps)
        event = good & (both < -eps)
        one = old[:,:,None] & ((a>eps)|(b>eps))
        dual = old[:,:,None] & (a>eps) & (b>eps)
        both_only = old[:,:,None] & (a < -eps) & (b < -eps) & (both > eps)
        def report(cond):
            return dict(**summarize(cond.any(2)),combinations=int(cond.sum()))
        stats = dict(any_single=report(one), two_singles=report(dual), both_only=report(both_only),
                     strict=report(event), loss_curvature_only=int(((abs(j[:,indices])<=eps) &
                         (abs(curv)>eps) & valid[:,:,None]).sum()))
        if direction == 1:
            back = down[:,indices]
            stats["strict_backup"] = report(event & (both+back>eps))
            stats["duplicate_repair"] = report(dual & (up[:,indices]>eps))
            stats["single_sufficient_threshold"] = summarize(old & (ward+page[:,l,4]>eps))
            stats["double_sufficient_threshold"] = summarize(old & (ward+page[:,l,5]>eps))
            # Restoring a pair does not imply re-entry. Require an actual top-five crossing.
            q = np.arange(len(p))[:,None]
            rank = np.argsort(-ref["ward128"],kind="stable")
            dropped = np.argsort(rank)[q,p] >= 5
            cutoff = ref["ward128"][q[:,0],rank[:,4]][:,None] - ref["ward128"][q,p]
            enter = one & dropped[:,:,None] & (np.maximum(a,b)-M > cutoff[:,:,None]+eps)
            stats["returned"] = report(enter)
            current = np.argsort(rank)[q,p] < 5
            sixth = ref["ward128"][q[:,0],rank[:,5]][:,None] - ref["ward128"][q,p]
            stats["backup_exited"] = report(event & (both+back>eps) & current[:,:,None] &
                                            (both-M < sixth[:,:,None]-eps))
        result.update({side+"_"+name: val for name,val in dict(single=one,dual=dual,event=event,
                        left=a,right=b,both=both,backup=down[:,indices],duplicate=up[:,indices]).items()})
        summary[side]=stats
    return summary, result, signs

def ratios(terms, ref, metadata, intents, protocol):
    body = []
    for q in ref["keys"]:
        d = metadata["tokens"][q]
        body.extend(np.tile(np.isin(np.arange(d["length"]),d["body"]),10))
    body = np.array(body)
    def aggregate(mask):
        by_query = np.add.reduceat(terms*mask[:,None],ref["starts"][:-1],axis=0)
        one,two,many,gain,repair,repeat = by_query.T
        stats = {}
        for key,num,den in [("multiple",two,one+two),("at_least_three",many,one+two),
                            ("recoverable",repair,two),("twice_recoverable",repeat,two)]:
            valid = den>0
            values = (num[valid]/den[valid])
            rows = np.array([values[intents[valid]==i].mean() for i in np.unique(intents[valid])])
            entry = paired(rows,np.zeros_like(rows),protocol)
            stats[key] = dict(macro=entry["mean"], ci=entry["interval"],
                              micro=float(num.sum()/den.sum()), excluded=int((~valid).sum()))
        return stats
    return {k:aggregate(v) for k,v in [("all",np.ones(len(body),bool)),("body",body),("other",~body)]}


def score_metrics(table, truth, ref):
    q = np.arange(len(table))[:,None]
    ranked = np.argsort(-table, axis=1,kind="stable")
    hits = truth[q,ranked]
    count = truth.sum(1)
    weights = 1/np.log2(np.arange(2,7))
    metrics = {"ndcg":(hits[:,:5]@weights)/np.cumsum(weights)[np.minimum(count,5)-1]}
    for k in [5,10,100]:
        metrics["recall"+str(k)] = hits[:,:k].sum(1)/count
    _,_,p,r,valid,*_ = pairs(ref,truth)
    ranks = np.argsort(ranked)
    flips = ranks[q,p]>ranks[q,r]
    return metrics,flips&valid,ranked[:,:100]


def compare(out, profile, values, info, signs, ref, truth, intents, protocol, source, scored):
    base = ref["ward128"]
    utility = ((values-values[:,:1])*signs.T[:,None,:]).sum(2)/len(base)
    selections = [searches(v) for v in utility]
    decisions = {key:np.array([d[key] for d in selections]) for key in selections[0]}
    decisions.update(calibration=info["calibration"], random=info["random"])
    p = np.arange(len(values))
    optimum = utility.max(1)
    baseline, old, _ = score_metrics(base,truth,ref)
    def by_intent(x):
        return np.bincount(intents,weights=x)/np.bincount(intents)
    data, report = {}, {}
    def record(name,table,mask=None):
        metrics,harmful,order = score_metrics(table,truth,ref)
        data[name+"_order"] = order
        data[name+"_ndcg"] = metrics["ndcg"]
        stats = {k:float(x.mean()) for k,x in metrics.items()}
        change = by_intent(metrics["ndcg"]-baseline["ndcg"])
        contrast = paired(change,np.zeros_like(change),protocol)
        stats.update(contrast=contrast, harmful=int(harmful.sum()),fixed=int((old&~harmful).sum()),
                     introduced=int((harmful&~old).sum()),
                     leave_one_out_min=float(((change.sum()-change)/(len(change)-1)).min()))
        if mask is not None:
            regret = optimum-utility[p,mask]
            stats.update(changed_pages=int((mask!=0).sum()), margin_gain=float(utility[p,mask].sum()),
                         regret=float(regret.sum()),suboptimal_pages=int((regret>1e-12).sum()))
        report[name] = stats
    record("ward",base)
    record("full",ref["full"])
    record("optimistic",np.where(truth,values.max(1).T,values.min(1).T))
    # These reconstructions use cached FP16 representatives. All queries share one mask per page.
    base_vectors = np.fromfile(FIXED/"ward128/pages.fp16",np.float16).reshape(452,128,128)
    qbank = questions(CACHE/"queries.npz")
    replay_cache = {}
    for method,mask in decisions.items():
        predicted = values[p,mask].T
        identity = mask.tobytes()
        if identity not in replay_cache:
            vectors = materialize(base_vectors,info["slots"],info["extra"],mask)
            packed = torch.from_numpy(vectors).cuda().float()
            actual = np.stack([maxsim(qbank[q],packed).cpu().numpy() for q in ref["keys"]])
            replay_cache[identity] = actual
        actual = replay_cache[identity]
        assert np.max(np.abs(actual-predicted)) < load(CONFIG)["margin_tolerance"]
        if method=="calibration":
            assert np.array_equal(actual,np.load(scored/(profile+"_calibration.npy")))
        record(method,actual,mask)
    for name in ["first","second","both"]:
        path = scored/(profile+"_"+name+".npy")
        if path.exists():
            record(name,np.load(path))
    delta = by_intent(data["exhaustive_ndcg"]-data["multistart_ndcg"])
    np.savez(out/"decisions.npz", utility=utility, **decisions, **data)
    return report, paired(delta,np.zeros_like(delta),protocol)


@torch.inference_mode()
def run(source,scored,out):
    setup()
    out.mkdir(parents=True, exist_ok=False)
    cfg = load(CONFIG)
    meta = load(scored/"metadata.json")
    protocol = load(ROOT/"reference-audit/protocol.json")["paired_bootstrap"]
    audit = load(scored/"scored.json")
    for p,h in audit["inputs"].items():
        assert digest(Path(p)) == h
    for p,h in audit["outputs"].items():
        assert digest(scored/p) == h
    built = load(source/"built.json")
    assert all(digest(Path(p)) == h for p,h in built["inputs"].items())
    ref = dict(np.load(scored/"reference.npz"))
    truth = np.array([np.isin(meta["ids"],meta["labels"][q]) for q in ref["keys"]])
    intents = np.array([meta["intent"][q] for q in ref["keys"]])
    assert np.all(np.bincount(intents)==4)
    for name in cfg["profiles"]:
        folder=out/name
        folder.mkdir()
        info = source/name/"choices.npz"
        assert digest(info)==built["profiles"][name]["choices_sha256"]
        arrays = dict(np.load(scored/(name+".npz")))
        values = arrays["values"]
        cells = four_cells(arrays["local"].astype(float),ref["details"].astype(float),ref,values,
                           cfg["blocks"],cfg["token_tolerance"])
        summary,events,signs = pair_stats(ref,truth,intents,cfg["margin_tolerance"],cells)
        proportions = ratios(cells[0],ref,meta,intents,protocol)
        np.savez(folder/"events.npz",**events,page_terms=cells[1],block_masks=np.stack(cells[3:5]),
                 interaction=cells[5],loss=cells[6],gain=cells[7])
        diagnoses = dict(ratios=proportions,interactions=cells[-1],pairs=summary)
        save(folder/"diagnostics.json",diagnoses)
        print(name,proportions["all"],cells[-1],flush=True)
        report, contrast = compare(folder,name,values,dict(np.load(info)),signs,ref,truth,intents,
                                   protocol,source,scored)
        save(folder/"ranking.json",dict(methods=report,exhaustive_minus_multistart=contrast))
        print({k:round(v["ndcg"],7) for k,v in report.items()},flush=True)
    sources = [Path(__file__),source/"built.json",scored/"scored.json",CONFIG]
    save(out/"analysis.json",dict(inputs={str(p):digest(p) for p in sources},protocol=protocol))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("scored",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.source,args.scored,args.output)
