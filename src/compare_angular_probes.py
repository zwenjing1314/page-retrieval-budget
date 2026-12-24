"""Cross-source, untrained diagnostics at a matched number of directions, positions and angles."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .build_angular_probes import CONFIG,response,setup
from .diagnose_edits import questions,read_index,ROOT
from .encode_economics import save
from .evaluation.ranking import paired
from .scoring import maxsim
from .utils.files import load,digest


def compute(name,source,out,cfg):
    assert name in ["shift","economics"]
    meta=load(source/"manifest.json")
    assert digest(source/"states.npz")==meta["choices"]
    assert all(digest(Path(p))==h for p,h in meta["inputs"].items())
    states=dict(np.load(source/"states.npz"))
    n=cfg["clusters"]*2
    cache=ROOT/(name+"-embeddings")
    folder=ROOT/("economics-fixed-128" if name=="economics" else "shift-retrieval")
    ids=load(cache/"ids.json")
    qs=questions(cache/"queries.npz")
    keys=list(qs)
    if name=="economics":
        raw=load(ROOT/"merge-replay/metadata.json")
        labels=[raw["labels"][q] for q in keys]
        group=np.array([raw["intent"][q] for q in keys])
    else:
        labels=[[int(q)] for q in keys]
        group=np.arange(len(keys))
    docs=np.array([row["source"] for row in load(ROOT/"role-coverage"/
                    ("economics.json" if name=="economics" else "shiftproject_test.json"))["pages"]])
    truth=np.array([np.isin(ids,r) for r in labels])
    qidx=np.arange(len(keys))
    page=np.arange(len(ids))
    vectors={}
    scores={}
    for method,k in [("ward128",128),("full",1024)]:
        report=load(folder/"summary.json")["methods"][method]
        assert digest(folder/(method+"-rankings.json"))==report["rankings_sha256"]
        frozen=load(folder/(method+"-rankings.json"))
        vectors[method]=read_index(folder,method,ids,k,report)
        table=np.stack([maxsim(q,vectors[method]).cpu().numpy() for q in qs.values()]).astype(float)
        assert all(list(np.argsort(-t,kind="stable")[:100])==frozen[q]["top100"] for q,t in zip(keys,table))
        scores[method]=table
    base=scores["ward128"]
    width=np.array([len(q) for q in qs.values()])
    tokens=torch.cat(list(qs.values()))
    mapping=torch.zeros((len(qs),len(tokens)),dtype=torch.float64,device="cuda")
    for i,(s,w) in enumerate(zip(np.r_[0,width.cumsum()],width)):
        mapping[i,s:s+w]=1
    changes=[]
    for p,v in enumerate(vectors["ward128"]):
        best,delta=response(tokens,v,states["slots"][p],states["vectors"][p])
        changes.append((mapping@delta.double()).cpu().numpy())
    delta=np.stack(changes,axis=1)
    delta=np.concatenate([np.zeros_like(delta[:,:,:1]),delta],axis=2)
    bias=np.c_[np.zeros(len(page)),states["bias"]]
    eps=cfg["precision_tolerance"]
    max_error={}
    def choose(mask):
        return base+delta[:,page,mask]
    for key,record in meta["policies"].items():
        path=source/key/"pages.fp16"
        assert digest(path)==record["sha256"]
        real=torch.from_numpy(np.fromfile(path,np.float16).reshape(len(ids),128,128)).cuda().float()
        actual=np.stack([maxsim(q,real).cpu().numpy() for q in qs.values()])
        error=float(np.max(abs(choose(states[key])-actual)))
        assert error<eps
        max_error[key]=error
        scores[key]=actual
    weights=1/np.log2(np.arange(2,7))
    def ndcg(s):
        ordered=np.argsort(-s,kind="stable")
        grades=truth[qidx[:,None],ordered[:,:5]]
        return (grades@weights)/np.cumsum(weights)[np.minimum(5,truth.sum(1))-1],ordered
    def grouping(x):
        return np.bincount(group,weights=x)/np.bincount(group)
    baseline,order=ndcg(base)
    _,ranks=ndcg(scores["full"])
    q=qidx[:,None]
    p=ranks[:,:5].repeat(5,axis=1)
    r=np.tile(ranks[:,5:10],(1,5))
    valid=truth[q,p]&~truth[q,r]
    margin=base[q,p]-base[q,r]
    erroneous=valid&(margin< -eps)
    correct=valid&(margin>eps)
    protocol=load(ROOT/"reference-audit/protocol.json")["paired_bootstrap"]
    def compare(table):
        nd,ranking=ndcg(table)
        reverse=np.argsort(ranking)
        wrong=reverse[q,p]>reverse[q,r]
        contrast=paired(grouping(nd),grouping(baseline),protocol)
        hit=truth[q,ranking[:,:5]].sum(1)/truth.sum(1)
        row=dict(ndcg=float(nd.mean()),recall5=float(hit.mean()),difference=contrast,
                 repaired=int((erroneous&~wrong).sum()),introduced=int((correct&wrong).sum()))
        if name=="shift":
            diffs=nd-baseline
            row["by_source"]={d:float(diffs[docs[list(map(int,keys))]==d].mean()) for d in sorted(set(docs))}
        return row
    result=dict(n=len(qs),valid=int(valid.sum()),wrong=int(erroneous.sum()),tolerance=eps,
                wrong_queries=int(erroneous.any(1).sum()),max_error=max_error,
                frozen={k:compare(scores[k]) for k in ["ward128","full"]})
    # Check both the original top-ten boundary and all known positive pages outside the top five.
    pos_rank=np.argsort(order)
    outside=truth&(pos_rank>=5)
    out_delta=base[qidx,order[:,4]][:,None]-base
    result.update(outside=int(outside.sum()),outside_queries=int(outside.any(1).sum()))
    angles={}
    for t,angle in enumerate(cfg["angles_radians"]):
        plain=f"angle{t}_cost0"
        penalized=f"angle{t}_cost1"
        left=states[plain]
        right=states[penalized]
        chosen=right>0
        masked=np.where(chosen,left,0)
        top=np.argsort(-states["fidelity"][:,t*n:(t+1)*n].max(1),kind="stable")[:chosen.sum()]
        matched=np.zeros_like(left)
        matched[top]=left[top]
        best=delta[:,:,1+t*n:1+(t+1)*n].max(2)
        worst=delta[:,:,1+t*n:1+(t+1)*n].min(2)
        recover=erroneous&(margin+best[q,p]>eps)
        joint=erroneous&(margin+best[q,p]-worst[q,r]>eps)
        enter=outside&(best>out_delta+eps)
        def summary(ev):
            return dict(count=int(ev.sum()),questions=int(ev.any(1).sum()),groups=len(set(group[ev.any(1)])))
        diag={}
        for key,mask in [("original_choice",left),("penalized",right),("same_pages",masked),("same_count",matched)]:
            predicted=bias[page,mask]
            avg=delta[:,page,mask]/width[:,None]
            actual=(avg*(~truth)).sum(0)/(~truth).sum(0)
            active=mask>0
            diag[key]=dict(changed=int(active.sum()),estimated_abs=float(abs(predicted).mean()),
                           unjudged_abs=float(abs(actual).mean()),
                           correlation=float(np.corrcoef(predicted[active],actual[active])[0,1]),
                           sign_match=float(((predicted[active]*actual[active])>0).mean()))
        overlap=width[:,None]*bias[page,left][None,:]
        values=delta[:,page,left]
        extra={plain+"_same_pages":choose(masked),plain+"_same_count":choose(matched),
               plain+"_offset":base+overlap,plain+"_residual":base+values-overlap}
        scores.update(extra)
        decomposition={}
        m0=base+values
        total=ndcg(m0)[0]
        residual=ndcg(extra[plain+"_residual"])[0]
        effect=total-residual
        decomposition.update(helps=int((effect>1e-12).sum()),hurts=int((effect< -1e-12).sum()),
                             mean=float(effect.mean()))
        better=paired(grouping(ndcg(scores[penalized])[0]),grouping(ndcg(choose(masked))[0]),protocol)
        angles[str(angle)]=dict(positive_only=summary(recover),both_pages=summary(joint),
            returned=summary(enter),policies={k:compare(scores[k]) for k in [plain,penalized,*extra]},
            drift=diag,estimate_effect=decomposition,comparison_on_same_pages=better,
            changed_choice_same_pages=int(((masked!=right)&chosen).sum()))
    result["angles"]=angles
    np.savez(out/"scores.npz",keys=keys,truth=truth,changes=delta,group=group,**scores)
    save(out/"summary.json",result)
    print(name,result["wrong"],[(a,v["positive_only"],v["returned"]) for a,v in angles.items()],flush=True)


@torch.inference_mode()
def run(out,source):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    cfg=load(CONFIG)
    inputs=[CONFIG,Path(__file__),ROOT/"merge-replay/metadata.json",ROOT/"reference-audit/protocol.json"]
    for name in cfg["sources"]:
        part=out/name
        part.mkdir()
        compute(name,source/name,part,cfg)
        inputs.append(source/name/"manifest.json")
    save(out/"inputs.json",{str(p):digest(p) for p in inputs})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("source",type=Path)
    args=parser.parse_args()
    run(args.output,args.source)
