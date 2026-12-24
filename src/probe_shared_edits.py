"""Within-corpus opportunity and leave-intent-out transfer of a single page edit."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .build_merge_blocks import setup,FIXED
from .diagnose_edits import CACHE,ROOT,questions
from .encode_economics import save
from .evaluation.ranking import paired, binary_metrics
from .probe_representatives import alternatives,unit
from .scoring import maxsim
from .utils.files import digest,load


def choices(utility, halves):
    # Row zero uses all observed intents. Other rows exclude one entire intent.
    result = []
    for subset in (halves, ~halves, np.ones_like(halves,bool)):
        subset=subset.copy()
        subset[0]=True
        scores=np.where(subset[None,:], utility, -np.inf)
        result.append(scores.argmax(1))
    return np.array(result)


def statistics(table,ref,events,meta,intent,protocol):
    ids=np.arange(len(table))[:,None]
    order=np.argsort(-table,kind="stable")
    def measures(ranks):
        return [binary_metrics(r[:100],set(meta["labels"][qid])) for qid,r in zip(ref["keys"],ranks)]
    old=measures(np.argsort(-ref["ward128"],kind="stable"))
    new=measures(order)
    vals=np.array([r["nDCG@5"] for r in new])
    gap=vals-np.array([r["nDCG@5"] for r in old])
    means=np.bincount(intent,weights=gap)/np.bincount(intent)
    pos,neg=events["p"],events["r"]
    rank=np.argsort(order)
    wrong=rank[ids,pos]>rank[ids,neg]
    repaired=~wrong&events["old"]
    introduced=wrong&events["valid"]&~events["old"]
    stats=dict(ndcg=float(vals.mean()),recall5=float(np.mean([r["Recall@5"] for r in new])),
               contrast=paired(means,np.zeros_like(means),protocol),
               fixed=int(repaired.sum()),introduced=int(introduced.sum()),
               repaired_intents=int(len(np.unique(intent[repaired.any(1)]))),
               repair_reentered=int((repaired&(rank[ids,pos]<5)&
                   (np.argsort(np.argsort(-ref["ward128"],kind="stable"))[ids,pos]>=5)).sum()))
    return stats, vals


@torch.inference_mode()
def run(blocks,scored,analysis,probe,out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    sources=load(probe/"probe.json")["inputs"]
    assert all(digest(Path(p))==h for p,h in sources.items())
    ref=dict(np.load(scored/"reference.npz"))
    meta=load(scored/"metadata.json")
    protocol=load(ROOT/"reference-audit/protocol.json")["paired_bootstrap"]
    cfg=load("configs/representative_probe.json")
    e=dict(np.load(analysis/"minimum_sse/events.npz"))
    original=np.load(blocks/"original.npy")
    ward=np.fromfile(FIXED/"ward128/pages.fp16",np.float16).reshape(452,128,128)
    raw=np.load(CACHE/"pages.npy",mmap_mode="r")
    bank=questions(CACHE/"queries.npz")
    qvec=[bank[q].cpu().double().numpy() for q in ref["keys"]]
    intent=np.array([meta["intent"][q] for q in ref["keys"]])
    assert np.all(np.bincount(intent)==4)
    qi,pair=np.nonzero(e["valid"])
    pos,neg=e["p"][qi,pair],e["r"][qi,pair]
    signs=np.zeros(ref["ward128"].shape)
    norm=1/e["valid"].sum(1)[qi]
    np.add.at(signs,(qi,pos),norm)
    np.add.at(signs,(qi,neg),-norm)
    strategies=["midpoint","endpoint","combined"]
    folds=len(np.unique(intent))+1
    code=np.zeros((3,folds,len(ward)),np.int64)
    reps=np.zeros((*code.shape,128),np.float16)
    slots=np.zeros_like(code)
    n=0
    for page,s in enumerate(signs.T):
        selected=np.flatnonzero(s)
        if not len(selected):
            continue
        labels=original[page]
        eligible=np.flatnonzero(np.bincount(labels)[labels]>1)
        members=labels[eligible]
        center=unit(ward[page,members].astype(float))
        vector=unit(raw[page,eligible].astype(float))
        directions=np.concatenate([unit((1-t)*center+t*vector).astype(np.float16)
                                   for t in cfg["steps"]])
        edits=np.tile(members,2)
        changes=np.array([alternatives(qvec[i],ward[page].astype(float),directions.astype(float),edits)
                          for i in selected])
        # Each training objective uses only its included query groups. A held-out-only page
        # remains unchanged. No ID, text or answer is used to produce the candidate vectors.
        term=changes*s[selected,None]
        utility=np.zeros((folds,len(edits)+1))
        utility[0,1:]=term.sum(0)
        utility[1:]=utility[0]
        for g in np.unique(intent[selected]):
            utility[g+1,1:]=term[intent[selected]!=g].sum(0)
        win=choices(utility,np.arange(len(edits)+1)<=len(members))
        active=win>0
        idx=win[active]-1
        item=(idx//len(members))*1024+eligible[idx%len(members)]+1
        code[:,:,page][active]=item
        slots[:,:,page][active]=edits[idx]
        reps[:,:,page][active]=directions[idx]
        n+=1
    result={}
    stored={}
    for method,strategy in enumerate(strategies):
        shared,holdout=np.empty_like(ref["ward128"]),np.empty_like(ref["ward128"])
        for group in range(folds):
            masks=code[method,group]
            pages=np.flatnonzero(masks)
            index=ward.copy()
            index[pages,slots[method,group,pages]]=reps[method,group,pages]
            matrix=torch.from_numpy(index).cuda().float()
            active=np.arange(len(intent)) if group==0 else np.flatnonzero(intent==group-1)
            target=shared if group==0 else holdout
            for row in active:
                target[row]=maxsim(bank[ref["keys"][row]],matrix).cpu().numpy()
        for run,table in [("visible",shared),("held",holdout)]:
            summary,perq=statistics(table,ref,e,meta,intent,protocol)
            key=strategy+"_"+run
            masks=code[method,0:1] if run=="visible" else code[method,1:]
            summary["changed_pages_mean"]=float((masks>0).sum(1).mean())
            summary["midpoint_pages_mean"]=float(((masks>0)&(masks<=1024)).sum(1).mean())
            result[key]=summary
            stored[key]=table
            stored[key+"_ndcg"]=perq
            print(key,summary,flush=True)
    for label in ["held","visible"]:
        delta=stored["combined_"+label+"_ndcg"]-stored["endpoint_"+label+"_ndcg"]
        means=np.bincount(intent,weights=delta)/np.bincount(intent)
        result["combined_minus_endpoint_"+label]=paired(means,np.zeros_like(means),protocol)
    np.savez(out/"tables.npz",code=code,**stored)
    sources.update({str(p):digest(p) for p in [Path(__file__),probe/"probe.json",scored/"metadata.json",
                                          ROOT/"reference-audit/protocol.json"]})
    save(out/"transfer.json",dict(inputs=sources,eligible_pages=n,measures=result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["blocks","scored","analysis","probe","output"]:
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(args.blocks,args.scored,args.analysis,args.probe,args.output)
