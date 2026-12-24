"""Separate action range from angle and quantify the scope of document overlap."""
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from .build_angular_probes import setup,CONFIG
from .compression.merge_blocks import partition
from .compression.ward_edits import cluster_means,unit
from .dataset.fingerprints import read_rows
from .dataset.external import fingerprint
from .diagnose_edits import ROOT,questions
from .encode_economics import save
from .probe_representatives import alternatives
from .utils.files import digest,load


def groups(pages,sets):
    links={p:{p} for p in pages}
    for bag in sets:
        united=set().union(*(links[p] for p in bag))
        for x in united:
            links[x]=united
    return sorted([sorted(s) for p,s in links.items() if p==min(s)])


def assess(name,out,cfg):
    econ=name=="economics"
    folder=ROOT/("economics-fixed-128" if econ else "shift-retrieval")
    cache=ROOT/(name+"-embeddings")
    cand=ROOT/"angular-candidates"/name
    check=load(cand/"manifest.json")
    for path,h in check["inputs"].items():
        assert digest(Path(path))==h
    for f,h in load(cache/"encoding.json")["sha256"].items():
        assert digest(cache/f)==h
    base=folder/"ward128/pages.fp16"
    assert digest(base)==load(folder/"summary.json")["methods"]["ward128"]["vectors_sha256"]
    ward=np.fromfile(base,np.float16).reshape(-1,128,128).astype(float)
    raw=np.load(cache/"pages.npy",mmap_mode="r")
    assert digest(cand/"states.npz")==check["choices"]
    subset=dict(np.load(cand/"states.npz"))
    rows=dict(np.load(ROOT/"angular-diagnostics"/name/"scores.npz"))
    full,compressed,truth,group=(rows[x] for x in ["full","ward128","truth","group"])
    cover=load(ROOT/"role-coverage"/("economics.json" if econ else "shiftproject_test.json"))
    docs=np.array([v["source"] for v in cover["pages"]])
    assert [v["page"] for v in cover["pages"]]==list(range(len(ward)))
    if econ:
        path=next((Path(load("configs/verification.json")["economics"])/"corpus").glob("*.parquet"))
        images=read_rows(path,["corpus-id","image"])
    else:
        path=next(Path("data/raw/vidore/shiftproject_test/data").glob("*.parquet"))
        images=read_rows(path,["image"])
    fp=load(ROOT/"image-audit/images.json")["fingerprints"]
    pictures={r.get("corpus-id",i):fingerprint(r,fp) for i,r in enumerate(images)}
    photos=defaultdict(set)
    for p,v in pictures.items():
        photos[v["rgb"]].add(docs[p])
    graph=[set(docs[mask]) for mask in truth]
    sizes=[groups(set(docs),s) for s in [graph,list(photos.values()),graph+list(photos.values()),
                                           graph+cover["similar_source_edges"]]]
    data=dict(components=sizes,single_source_questions=sum(len(g)==1 for g in graph),
              intact_intents=len(set(group[i] for i,g in enumerate(graph) if len(g)==1)))
    hit=0
    repeat=np.zeros_like(truth)
    for g in set(group):
        repeat[group==g]=truth[group!=g].any(0)
    data["repeat_positives"]=int((repeat&truth).sum())
    data["positive_links"]=int(truth.sum())
    q=np.arange(len(truth))[:,None]
    order=np.argsort(-full,kind="stable")
    front=order[:,:10]
    competes=defaultdict(set)
    for i,(ranking,mask) in enumerate(zip(front,truth)):
        for p in ranking:
            if mask[p]:
                break
            if all((int(pictures[p]["phash"],16)^int(pictures[r]["phash"],16)).bit_count()>6 for r in np.flatnonzero(mask)):
                competes[p].add(group[i])
    data["above_best_dual"]=sum(bool(bank-set(group[truth[:,p]])) and bool(truth[:,p].any()) for p,bank in competes.items())
    p,r=order[:,:5].repeat(5,axis=1),np.tile(order[:,5:10],(1,5))
    gap=compressed[q,p]-compressed[q,r]
    error=truth[q,p]&~truth[q,r]&(gap < -cfg["precision_tolerance"])
    po=np.argsort(-compressed,kind="stable")
    pos_rank=np.argsort(po)
    threshold=compressed[np.arange(len(truth)),po[:,4]][:,None]-compressed
    need=set(zip(*np.where(truth&(pos_rank>=5))))
    need.update((i,p[i,j]) for i,j in zip(*np.where(error)))
    if econ:
        transfer=dict(np.load(ROOT/"representative-transfer/tables.npz"))
        assert np.array_equal(load(ROOT/"merge-replay/metadata.json")["ids"],list(range(len(docs))))
        assert np.array_equal(rows["keys"],np.load(ROOT/"merge-replay/reference.npz")["keys"])
        original=po[:,:5]
        data["history"]={}
        for magic in ["midpoint_held","endpoint_held","combined_held"]:
            new=np.argsort(-transfer[magic],kind="stable")[:,:5]
            discounts=1/np.log2(np.arange(2,7))
            den=np.cumsum(discounts)[np.minimum(5,truth.sum(1))-1]
            parts=[]
            for cohort in (truth&repeat,truth&~repeat):
                change=((cohort[q,new]*discounts).sum(1)-(cohort[q,original]*discounts).sum(1))/den
                parts.append(dict(delta=float(change.mean()),improved=int((change>1e-12).sum()),worse=int((change< -1e-12).sum())))
            data["history"][magic]=parts
    queries=questions(cache/"queries.npz")
    opts=["narrow_midpoint","narrow_endpoint","wide_midpoint","wide_endpoint","wide_small_angle","wide_large_angle"]
    tables={k:np.zeros_like(compressed) for k in opts}
    results=[]
    angles=cfg["angles_radians"]
    cpu_check=0.
    for i in sorted({p for j,p in need}):
        x=unit(torch.tensor(raw[i],device="cuda"))
        l,_=partition(x.cpu().double().numpy(),128)
        assert np.array_equal(cluster_means(x,l,128).cpu().numpy(),ward[i])
        members=np.flatnonzero(np.bincount(l)[l]>1)
        origin=raw[i,members].astype(float)
        origin/=np.linalg.norm(origin,axis=1,keepdims=True)
        mean=ward[i,l[members]]
        mean=mean/np.linalg.norm(mean,axis=1,keepdims=True)
        mid=mean+origin
        mid/=np.linalg.norm(mid,axis=1,keepdims=True)
        inner=(mean*origin).sum(1)
        tangent=origin-mean*inner[:,None]
        tangent/=np.linalg.norm(tangent,axis=1,keepdims=True).clip(min=1e-10)
        feasible=inner<np.cos(max(angles))
        directions=[mid,origin]+[mean*np.cos(t)+tangent*np.sin(t) for t in angles]
        selected=np.isin(members,subset["patches"][i])
        assert selected.sum()==2*cfg["clusters"]
        for j in sorted(q for q,t in need if t==i):
            query=queries[rows["keys"][j]].cpu().double().numpy()
            improvements=[]
            for d in directions:
                a=alternatives(query,ward[i],d.astype(np.float16).astype(float),l[members])
                improvements.append(a)
            values=[a[selected].max() for a in improvements[:2]]+[a.max() for a in improvements[:2]]
            values.extend(a[feasible].max() for a in improvements[2:])
            for k,val in zip(opts,values):
                tables[k][j,i]=max(0,val)
            fast=alternatives(query,ward[i],subset["vectors"][i].astype(float),subset["slots"][i])
            cpu_check=max(cpu_check,float(np.max(abs(fast-rows["changes"][j,i,1:]))))
    assert cpu_check<cfg["precision_tolerance"]
    data["max_narrow_error"]=cpu_check
    for k in opts:
        recovered=error&((gap+tables[k][q,p])>cfg["precision_tolerance"])
        entered=truth&(pos_rank>=5)&(tables[k]>threshold+cfg["precision_tolerance"])
        data[k]=dict(repairs=int(recovered.sum()),repair_questions=int(recovered.any(1).sum()),
            returns=int(entered.sum()),return_questions=int(entered.any(1).sum()),
            return_sources=len(set(docs[np.where(entered)[1]])))
    if econ:
        assert data["wide_midpoint"]["repairs"]==82 and data["wide_endpoint"]["repairs"]==93
    print(name,data["above_best_dual"],data["repeat_positives"],[len(g) for g in sizes],
          [(k,data[k]["repairs"],data[k]["returns"]) for k in opts])
    save(out/(name+".json"),data)
    np.savez(out/(name+".npz"),**tables)


@torch.inference_mode()
def run(out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    cfg=load(CONFIG)
    for name in cfg["sources"]:
        assess(name,out,cfg)
    files=[CONFIG,Path(__file__),ROOT/"representative-transfer/tables.npz",
           ROOT/"role-coverage/summary.json"]+[ROOT/"angular-diagnostics"/n/"scores.npz" for n in cfg["sources"]]
    save(out/"inputs.json",{str(p):digest(p) for p in files})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
