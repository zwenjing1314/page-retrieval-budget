"""Matched angular edits with query-independent candidate generation and held-out probes."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import torch

from .build_merge_blocks import setup
from .compression.merge_blocks import partition
from .compression.ward_edits import cluster_means, unit
from .diagnose_edits import questions, pack, read_index, ROOT, CAL
from .encode_economics import save
from .utils.files import digest,load

CONFIG=Path("configs/representative_scope.json")


def candidates(raw,ward,config):
    """Two directions within each dispersed group, identical angular distances."""
    normed=unit(raw)
    x=normed.cpu().double().numpy()
    labels,_=partition(x,len(ward))
    assert torch.equal(cluster_means(normed,labels,len(ward)),ward)
    groups=np.bincount(labels)
    center=np.zeros((len(ward),x.shape[1]))
    np.add.at(center,labels,x)
    center/=groups[:,None]
    lengths=np.linalg.norm(center,axis=1)
    center/=lengths[:,None]
    cos=(x*center[labels]).sum(1)
    allowed=cos<np.cos(max(config["angles_radians"]))
    patches=[]
    for j in np.argsort(lengths,kind="stable"):
        valid=np.flatnonzero(allowed & (labels==j))
        if len(valid)<2:
            continue
        a=valid[np.argmin(cos[valid])]
        other=valid[valid!=a]
        b=other[np.argmin(x[other]@x[a])]
        patches.extend([a,b])
        if len(patches)==2*config["clusters"]:
            break
    if len(patches)!=2*config["clusters"]:
        raise ValueError("Candidate coverage insufficient")
    slots=labels[patches]
    c=center[slots]
    d=x[patches]-c*cos[patches,None]
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    angles=np.repeat(config["angles_radians"],len(patches))
    vectors=np.concatenate([np.cos(t)*c+np.sin(t)*d for t in config["angles_radians"]]).astype(np.float16)
    ids=np.tile(slots,len(config["angles_radians"]))
    actual=unit(ward[ids].double()).cpu().numpy()
    rebuilt=vectors.astype(float)
    rebuilt/=np.linalg.norm(rebuilt,axis=1,keepdims=True)
    err=abs(np.arccos(np.clip((actual*rebuilt).sum(1),-1,1))-angles).max()
    return ids,np.array(patches),vectors,err


def response(tokens,ref,slots,vectors):
    a=tokens@ref.T
    best,ix=a.topk(2,dim=1)
    outside=torch.where(ix[:,:1]==torch.as_tensor(slots,device=ref.device)[None],best[:,1:2],best[:,:1])
    option=tokens@torch.from_numpy(vectors).cuda().float().T
    return best[:,:1],torch.maximum(outside,option)-best[:,:1]


def write(out,origin,base,slots,vectors,mask):
    out.mkdir()
    idx=base.copy()
    p=np.flatnonzero(mask)
    sel=mask[p]-1
    idx[p,slots[p,sel]]=vectors[p,sel]
    idx.tofile(out/"pages.fp16")
    for n in ("ids.json","layout.json"):
        shutil.copyfile(origin/n,out/n)
    assert np.array_equal(np.fromfile(out/"pages.fp16",np.float16),idx.ravel())
    length=sum(p.stat().st_size for p in out.iterdir())
    assert length==sum(p.stat().st_size for p in origin.iterdir())
    return dict(bytes=length,changed=len(p),sha256=digest(out/"pages.fp16"))


def build(name,out,cfg):
    folder=ROOT/("economics-fixed-128" if name=="economics" else "shift-retrieval")
    cache=ROOT/(name+"-embeddings")
    meta=load(folder/"summary.json")["methods"]
    assert all(digest(cache/n)==h for n,h in load(cache/"encoding.json")["sha256"].items())
    ids=load(cache/"ids.json")
    assert ids==list(range(len(ids)))
    ward=read_index(folder,"ward128",ids,128,meta["ward128"])
    full=read_index(folder,"full",ids,1024,meta["full"])
    raw=torch.from_numpy(np.load(cache/"pages.npy")).cuda()
    tokens,weights=pack(questions(CAL/"calibration.npz"))
    assert len(tokens)==793
    data=[]
    for i,w in enumerate(ward):
        slots,patches,vectors,err=candidates(raw[i],w,cfg)
        best,change=response(tokens,w,slots,vectors)
        target=(tokens@full[i].T).amax(1,keepdim=True)
        fidelity=((abs(target-best)-abs(target-best-change)).double()*weights[:,None]).sum(0)
        bias=(change.double()*weights[:,None]).sum(0)
        data.append((slots,patches,vectors,err,fidelity.cpu().numpy(),bias.cpu().numpy()))
        if (i+1)%250==0:
            print(name,i+1,flush=True)
    slots,patches,vectors,errors,fidelity,bias=map(np.stack,zip(*data))
    base=ward.half().cpu().numpy()
    decisions={}
    saved={}
    n=cfg["clusters"]*2
    for j,_ in enumerate(cfg["angles_radians"]):
        for penalty in cfg["penalties"]:
            key=f"angle{j}_cost{int(penalty)}"
            u=(fidelity-penalty*abs(bias))[:,j*n:(j+1)*n]
            winner=np.c_[np.zeros(len(u)),u].argmax(1)
            mask=np.where(winner>0,winner+j*n,0)
            decisions[key]=mask
            saved[key]=write(out/key,folder/"ward128",base,slots,vectors,mask)
    np.savez(out/"states.npz",slots=slots,patches=patches,vectors=vectors,bias=bias,
             fidelity=fidelity,**decisions)
    inputs=[cache/"encoding.json",folder/"summary.json",CAL/"encoding.json",CONFIG,Path(__file__)]
    save(out/"manifest.json",dict(angles=cfg["angles_radians"],error=float(errors.max()),
         policies=saved,choices=digest(out/"states.npz"),inputs={str(p):digest(p) for p in inputs}))
    print(name,float(errors.max()),{k:v["changed"] for k,v in saved.items()},flush=True)


@torch.inference_mode()
def run(out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    cfg=load(CONFIG)
    assert digest(CAL/"calibration.npz")==load(CAL/"encoding.json")["sha256"]
    for name in cfg["sources"]:
        folder=out/name
        folder.mkdir()
        build(name,folder,cfg)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
