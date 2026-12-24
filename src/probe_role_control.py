"""Check held-intent transfer against a page-role control with query pairing removed."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .build_merge_blocks import setup,FIXED
from .diagnose_edits import CACHE,ROOT,questions
from .encode_economics import save
from .probe_representatives import unit
from .probe_shared_edits import statistics
from .evaluation.ranking import paired
from .utils.files import load,digest


@torch.inference_mode()
def run(blocks,scored,analysis,transfer,out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    sources=load(transfer/"transfer.json")["inputs"]
    assert all(digest(Path(p))==h for p,h in sources.items())
    ref=dict(np.load(scored/"reference.npz"))
    meta=load(scored/"metadata.json")
    pconf=load(ROOT/"reference-audit/protocol.json")["paired_bootstrap"]
    e=dict(np.load(analysis/"minimum_sse/events.npz"))
    previous=dict(np.load(transfer/"tables.npz"))
    originals=np.load(blocks/"original.npy")
    ward=np.fromfile(FIXED/"ward128/pages.fp16",np.float16).reshape(452,128,128)
    raw=np.load(CACHE/"pages.npy",mmap_mode="r")
    bank=questions(CACHE/"queries.npz")
    qs=[bank[q] for q in ref["keys"]]
    lengths=np.array(list(map(len,qs)))
    tokens=torch.cat(qs)
    intent=np.array([meta["intent"][q] for q in ref["keys"]])
    selectors=torch.zeros((len(qs),len(tokens)),device="cuda")
    start=0
    for i,length in enumerate(lengths):
        selectors[i,start:start+length]=1
        start+=length
    qi,j=np.nonzero(e["valid"])
    pos,neg=e["p"][qi,j],e["r"][qi,j]
    weight=1/e["valid"].sum(1)[qi]
    signs=np.zeros_like(ref["ward128"])
    np.add.at(signs,(qi,pos),weight)
    np.add.at(signs,(qi,neg),-weight)
    held=np.arange(58)[:,None]==intent[None,:]
    assert np.all(held.sum(1)==4)
    train=(~held).astype(float)
    prior=train @ signs
    offsets={name:np.zeros_like(signs) for name in ["observed","unpaired","offset","centered","body","other"]}
    choices=np.zeros((58,len(ward)),np.int64)
    partial=torch.zeros_like(selectors)
    for i,q in enumerate(ref["keys"]):
        partial[i,np.array(meta["tokens"][q]["body"])+int(lengths[:i].sum())]=1
    fitted=previous["code"][1,1:]
    changed=0
    observed_signal=(train @ (signs!=0).astype(float))>0
    assert (fitted[~observed_signal]==0).all()
    for p in np.flatnonzero(np.any(signs!=0,axis=0)):
        labels=originals[p]
        members=np.flatnonzero(np.bincount(labels)[labels]>1)
        repl=unit(raw[p,members].astype(float)).astype(np.float16)
        idx=torch.as_tensor(labels[members],device="cuda")
        base=tokens@torch.from_numpy(ward[p]).cuda().float().T
        top,winner=base.topk(2,dim=1)
        untouched=torch.where(winner[:,:1]==idx[None,:],top[:,1:2],top[:,:1])
        delta=torch.maximum(untouched,tokens@torch.from_numpy(repl).cuda().float().T)-top[:,:1]
        impacts=(selectors@delta).double().cpu().numpy()
        body=(partial@delta).double().cpu().numpy()
        # Expected margin under uniform permutation of the 228 remaining queries.
        avg=train@impacts/228.
        null=prior[:,p,None]*avg
        null[np.abs(prior[:,p])<1e-12]=0
        candidates=np.r_[0,members+1025]
        pick=np.c_[np.zeros(58),null].argmax(1)
        choices[:,p]=candidates[pick]
        actual=np.searchsorted(candidates,fitted[:,p])
        assert np.array_equal(candidates[actual],fitted[:,p])
        teacher=(train*signs[:,p][None,:])@impacts
        exact=np.c_[np.zeros(58),teacher]
        assert (exact.max(1)-exact[np.arange(58),actual]).max()<2e-5
        changed+=int((pick!=actual).sum())
        def lookup(table,which):
            return np.c_[np.zeros(len(qs)),table][np.arange(len(qs)),which[intent]]
        observed=lookup(impacts,actual)
        offsets["observed"][:,p]=observed
        offsets["unpaired"][:,p]=lookup(impacts,pick)
        # Estimate the query-invariant per-token offset from training intents only.
        scalar=(train@(impacts/lengths[:,None]))/228.
        offsets["offset"][:,p]=np.c_[np.zeros(58),scalar][intent,actual[intent]]*lengths
        offsets["centered"][:,p]=observed-offsets["offset"][:,p]
        offsets["body"][:,p]=lookup(body,actual)
        offsets["other"][:,p]=observed-offsets["body"][:,p]
    observed=ref["ward128"]+offsets["observed"]
    diff=np.max(abs(observed-previous["endpoint_held"]))
    assert diff<2e-5
    assert np.array_equal(np.argsort(-observed,kind="stable")[:,:5],
                          np.argsort(-previous["endpoint_held"],kind="stable")[:,:5])
    summary={}
    for name,delta in offsets.items():
        scores=ref["ward128"]+delta
        stats,vals=statistics(scores,ref,e,meta,intent,pconf)
        changes=previous["endpoint_held_ndcg"]-vals
        grouped=np.bincount(intent,weights=changes)/4
        stats["observed_minus_control"]=paired(grouped,np.zeros_like(grouped),pconf)
        summary[name]=stats
        print(name,stats["ndcg"],stats["fixed"],stats["introduced"],stats["observed_minus_control"],flush=True)
    np.savez(out/"controls.npz",**offsets,unpaired_choice=choices)
    sources.update({str(p):digest(p) for p in [Path(__file__),transfer/"tables.npz"]})
    save(out/"control.json",dict(inputs=sources,max_score_error=float(diff),differing_choices=changed,
                  observed_positive=int(observed_signal[intent[qi],pos].sum()),
                  observed_competitor=int(observed_signal[intent[qi],neg].sum()),measures=summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ["blocks","scored","analysis","transfer","output"]:
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    run(args.blocks,args.scored,args.analysis,args.transfer,args.output)
