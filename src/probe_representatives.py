"""Post-hoc paired feasibility of midpoint and endpoint edits, never a deployable ranker."""
import argparse
from pathlib import Path

import numpy as np

from .encode_economics import save
from .utils.files import digest,load


def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.all(length>0):
        raise ValueError("Zero direction")
    return x/length


def alternatives(q,old,directions,members):
    sim = q @ old.T
    best_idx = np.argmax(sim,axis=1)
    best = sim[np.arange(len(q)),best_idx]
    runner = np.partition(sim,-2,axis=1)[:,-2]
    outside = np.where(best_idx[:,None]==members,runner[:,None],best[:,None])
    new = np.maximum(outside,q @ directions.T)
    return (new-best[:,None]).sum(0)


def run(blocks,scored,analysis,out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    out.mkdir(parents=True,exist_ok=False)
    config=Path("configs/representative_probe.json")
    cfg=load(config)
    eps=cfg["margin_tolerance"]
    assert cfg["steps"]==[0.5,1.0] and cfg["capacity"]==128
    ref=dict(np.load(scored/"reference.npz"))
    meta=load(scored/"metadata.json")
    fixed=Path("runs/economics-fixed-128")
    original=blocks/"original.npy"
    assert digest(original)==load(blocks/"built.json")["assignment_sha256"]
    labels=np.load(original)
    ward_path=fixed/"ward128/pages.fp16"
    assert digest(ward_path)==load(fixed/"summary.json")["methods"]["ward128"]["vectors_sha256"]
    ward=np.fromfile(ward_path,np.float16).reshape(452,128,128).astype(float)
    cache=Path("runs/economics-embeddings")
    assert all(digest(cache/n)==h for n,h in load(cache/"encoding.json")["sha256"].items())
    raw=np.load(cache/"pages.npy",mmap_mode="r")
    with np.load(cache/"queries.npz") as qs:
        queries=[qs[q].astype(float) for q in ref["keys"]]
    events=analysis/"minimum_sse/events.npz"
    e=dict(np.load(events))
    qi,j=np.nonzero(e["valid"])
    pos,neg=e["p"][qi,j],e["r"][qi,j]
    gap=e["ward"][qi,j]
    old=e["old"][qi,j]
    assert len(gap)==1558 and int(old.sum())==126
    assert np.array_equal(gap,ref["ward128"][qi,pos]-ref["ward128"][qi,neg])
    assert np.all(np.abs(gap)>eps)
    ranks=np.argsort(-ref["ward128"],kind="stable")
    posrank=np.argsort(ranks)[qi,pos]
    threshold=ref["ward128"][qi,ranks[qi,4]]-ref["ward128"][qi,pos]
    possible=np.zeros((len(gap),2),bool)
    returns=possible.copy()
    safe=possible.copy()
    maximum=np.zeros((len(gap),2))
    probes=[]
    for p in np.unique(pos):
        target=np.flatnonzero(pos==p)
        cases=np.flatnonzero((pos==p)|(neg==p))
        rows, inv=np.unique(qi[cases],return_inverse=True)
        inv=inv.ravel()
        offsets=np.r_[0,np.cumsum([len(queries[i]) for i in rows])]
        tokens=np.concatenate([queries[i] for i in rows])
        ids=labels[p]
        eligible=np.flatnonzero(np.bincount(ids)[ids]>1)
        groups=ids[eligible]
        source=unit(raw[p,eligible].astype(float))
        mean=unit(ward[p,groups])
        dirs = [unit((1-t)*mean+t*source).astype(np.float16).astype(float) for t in cfg["steps"]]
        delta = alternatives(tokens,ward[p],np.concatenate(dirs),np.tile(groups,2))
        # Recompute within each query, preserving the winning-token maximum.
        changes=np.stack([alternatives(tokens[a:b],ward[p],np.concatenate(dirs),np.tile(groups,2))
                          for a,b in zip(offsets[:-1],offsets[1:])])
        np.testing.assert_allclose(changes.sum(0),delta,rtol=0,atol=1e-10)
        values=changes[inv].reshape(len(cases),2,len(groups))
        margins=gap[cases,None,None] + np.where((pos[cases]==p)[:,None,None],values,-values)
        rescue=margins>eps
        other_ok=(margins[~old[cases]]>eps).all(axis=0)
        loc=np.searchsorted(cases,target)
        possible[target]=rescue[loc].any(2)
        maximum[target]=values[loc].max(2)
        safe[target]=(rescue[loc] & other_ok[None,:,:]).any(2)
        returns[target]=((values[loc]>threshold[target,None,None]+eps)&rescue[loc]).any(2)
        for row,hit in zip(target,loc):
            if not old[row]:
                continue
            for step in range(2):
                k=int(values[hit,step].argmax())
                idx=groups[k]
                check=ward[p].copy()
                check[idx]=dirs[step][k]
                q=queries[qi[row]]
                diff=(q@check.T).max(1).sum()-(q@ward[p].T).max(1).sum()
                assert abs(diff-maximum[row,step])<1e-10
                probes.append(dict(query=str(ref["keys"][qi[row]]),page=int(p),competitor=int(neg[row]),
                            step=cfg["steps"][step],cluster=int(idx),member=int(eligible[k]),
                            original=float(gap[row]),best=float(gap[row]+diff),
                            other_at_same_member=float(margins[hit,1-step,k]),
                            no_new_pair_error=bool(safe[row,step]),old_rank=int(posrank[row]+1),
                            possible_reentry=bool(returns[row,step] and posrank[row]>=5)))
    def describe(flags):
        keys=[str(ref["keys"][i]) for i in qi[flags]]
        return dict(pairs=len(keys),queries=len(set(keys)),intents=len(set(meta["intent"][q] for q in keys)),
                    pages=int(len(np.unique(pos[flags]))))
    result={}
    for s,key in enumerate(["midpoint","endpoint"]):
        result[key]=dict(any_repair=describe(old&possible[:,s]),
                         exclusive=describe(old&possible[:,s]&~possible[:,1-s]),
                         reentry=describe(old & returns[:,s]&(posrank>=5)),
                         without_new_errors=describe(old&safe[:,s]))
    save(out/"cases.json",probes)
    files=[Path(__file__),config,original,ward_path,events,scored/"reference.npz",cache/"encoding.json"]
    save(out/"probe.json",dict(measures=result,inputs={str(p):digest(p) for p in files}))
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["blocks","scored","analysis","output"]:
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(args.blocks,args.scored,args.analysis,args.output)
