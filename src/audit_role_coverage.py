"""Structural inventory plus descriptive role counts from previously frozen rankings."""
import argparse
from collections import defaultdict,Counter
from pathlib import Path
from itertools import combinations

import numpy as np

from training.prepare_pdf_development import question
from .dataset.external import fingerprint
from .dataset.fingerprints import read_rows
from .encode_economics import save
from .evaluation.graded import graded_metrics
from .utils.files import load,digest,check_snapshot

ROOT = Path("runs")
BAL = ROOT/"balanced-split"
SEALED = {"vidore_v3_hr":"hr-retrieval","shiftproject_test":"shift-retrieval",
          "economics":"economics-fixed-128","development":"development-retrieval"}


def stats(v):
    return np.quantile(list(v),[0,.25,.5,.75,1]).tolist()


def measure(out,name,pages,queries,links):
    # Page IDs are local keys. Unknown source groups remain explicitly unknown.
    assert queries.keys()==links.keys() and all(v.keys()<=pages.keys() and v for v in links.values())
    doc = {i:r[0] for i,r in pages.items()}
    rgb = {i:r[1]["rgb"] for i,r in pages.items()}
    bits = {i:int(r[1]["phash"],16) for i,r in pages.items()}
    source = defaultdict(set)
    for p,g in doc.items():
        if g is not None:
            source[g].add(p)
    group = {q:v[1] for q,v in queries.items()}
    def similar(p,r):
        return (bits[p]^bits[r]).bit_count()<=6
    duplicates=Counter(rgb.values())
    near=exact_cross=near_cross=0
    edges=set()
    for p,r in combinations(pages,2):
        if similar(p,r):
            near+=int(rgb[p]!=rgb[r])
            if doc[p]!=doc[r]:
                exact_cross+=int(rgb[p]==rgb[r])
                near_cross+=1
                edges.add(tuple(sorted((doc[p],doc[r]))))
    pos,doc_q=defaultdict(set),defaultdict(set)
    roles=defaultdict(set)
    same=defaultdict(set)
    count_other=[]
    has_duplicate=0
    spanning=0
    for q,pp in links.items():
        ds={doc[p] for p in pp if doc[p] is not None}
        spanning+=len(ds)>1
        for p in pp:
            pos[p].add(q)
        for d in ds:
            doc_q[d].add(q)
        if ds:
            count_other.append(len(set.union(*(source[d] for d in ds))-pp.keys()))
        has_duplicate+=any(duplicates[rgb[p]]>sum(rgb[r]==rgb[p] for r in pp) for p in pp)
    def unique(qs):
        return {group[q] for q in qs}
    summary=dict(pages=len(pages),documents=len(source) or None,questions=len(queries),
        normalized_texts=len({v[0] for v in queries.values()}),intent_or_text_groups=len(set(group.values())),
        unique_rgb=len(duplicates),exact_duplicate_queries=has_duplicate,near_pairs=near,
        cross_doc_exact_pairs=exact_cross,cross_doc_similar_pairs=near_cross,
        cross_doc_edges=len(edges),multi_doc_queries=spanning if source else None,
        positive_pages=len(pos),multi_positive=sum(len(v)>1 for v in links.values()),
        judgments=Counter(g for v in links.values() for g in v.values()),
        other_pages=stats(count_other) if count_other else None,
        positive_per_page=stats(len(pos[p]) for p in pages),
        positive_per_labeled=stats(len(pos[p]) for p in pages if pos[p]),
        questions_per_doc=stats(len(doc_q[d]) for d in source) if source else None,
        per_page_histogram=Counter(len(pos[p]) for p in pages))
    if name in SEALED:
        folder=ROOT/SEALED[name]
        frozen=load(folder/"summary.json")["methods"]
        summary["scores"]={}
        for kind in ["full","ward128"]:
            path=folder/(kind+"-rankings.json")
            info=frozen[kind]
            assert digest(path)==info.get("rankings_sha256",info.get("sha256"))
            records=load(path)
            assert set(records)==queries.keys()
            first=perfect=potential_near=potential_exact=0
            vals=[]
            depth_counts={}
            for q,v in records.items():
                order=v.get("top100",v.get("order"))
                pp=links[q]
                first+=order[0] in pp
                score=graded_metrics(order,pp)["nDCG@5"]
                vals.append(score)
                perfect+=score>=1-1e-12
            assert abs(np.mean(vals)-info["mean"]["nDCG@5"])<1e-10
            summary["scores"][kind]=dict(ndcg=float(np.mean(vals)),top1=first,perfect=perfect)
            if kind!="full":
                continue
            for depth in [5,10,20]:
                roles.clear()
                same.clear()
                raw=defaultdict(set)
                excluded=exact_excluded=total=same_total=queries_same=0
                for q,v in records.items():
                    order=v.get("top100",v.get("order"))
                    pp=links[q]
                    ds={doc[p] for p in pp}
                    has=False
                    for p in order[:depth]:
                        if p in pp:
                            continue
                        raw[p].add(q)
                        if any(similar(p,r) for r in pp):
                            excluded+=1
                            exact_excluded+=any(rgb[p]==rgb[r] for r in pp)
                            continue
                        roles[p].add(q)
                        total+=1
                        if doc[p] in ds:
                            same[p].add(q)
                            same_total+=1
                            has=True
                    queries_same+=has
                def dual(p,bank,k=1):
                    return len(unique(pos[p]))>=k and len(unique(bank.get(p,()))-unique(pos[p]))>=k
                depth_counts[depth]=dict(raw_dual=sum(dual(p,raw) for p in pages),
                  dual=sum(dual(p,roles) for p in pages),dual2=sum(dual(p,roles,2) for p in pages),
                  same_dual=sum(dual(p,same) for p in pages),
                  queries_same=queries_same,same_neg=same_total,unjudged=total,
                  excluded=excluded,exact_excluded=exact_excluded)
                if depth==10:
                    role_table={p:(len(roles[p]),len(unique(roles[p])-unique(pos[p])),
                                   len(unique(same[p])-unique(pos[p]))) for p in pages}
            summary["competitors"]=depth_counts
    else:
        role_table={p:(None,None,None) for p in pages}
    docs=[dict(source=d,pages=len(source[d]),questions=len(doc_q[d]),
               intents_or_texts=len(unique(doc_q[d])),positive_pages=sum(bool(pos[p]) for p in source[d]),
               dual=sum(bool(pos[p]) and bool(role_table[p][1]) for p in source[d]) if name in SEALED else None)
          for d in sorted(source)]
    counts=[dict(page=p,source=doc[p],positive_questions=len(pos[p]),positive_groups=len(unique(pos[p])),
                 competitors=role_table[p][0],other_hard_groups=role_table[p][1],
                 same_source_hard_groups=role_table[p][2],identical_pages=duplicates[rgb[p]]-1) for p in pages]
    save(out/(name+".json"),dict(summary=summary,documents=docs,pages=counts,similar_source_edges=sorted(edges)))
    return summary

def run(out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    out.mkdir(parents=True,exist_ok=False)
    files=defaultdict(list)
    for item in load(ROOT/"verify-local/datasets.json")["files"]:
        path=Path(item["path"])
        assert digest(path)==item["sha256"]
        files[path.parts[-3]].append(path)
    data=Path(load("configs/verification.json")["economics"])
    assert check_snapshot(data)==load(ROOT/"economics-embeddings/encoding.json")["snapshots"]["economics"]
    files["economics"]=[next((data/d).glob("*.parquet")) for d in ("corpus","queries","qrels")]
    cache_file=ROOT/"image-audit/images.json"
    assert digest(cache_file)==load(BAL/"summary.json")["cache_sha256"]
    cache=load(cache_file)["fingerprints"]
    config=load(ROOT/"reference-audit/inputs.json")
    intents={str(q):i for i,g in enumerate(load(config["intent_mapping"])) for q in g["query_ids"].values()}
    result={}
    all_images={}
    def record(name,pages,queries,links):
        item=measure(out,name,pages,queries,links)
        all_images[name]={r[1]["rgb"] for r in pages.values()}
        result[name]=item
        print(name,item["documents"],item["pages"],item["questions"],item.get("competitors",{}).get(10),flush=True)
    for name,paths in files.items():
        pages,queries,links={},{},defaultdict(dict)
        hr=name=="vidore_v3_hr"
        econ=name=="economics"
        pid,qid=("corpus_id","query_id") if hr else ("corpus-id","query-id")
        for path in sorted(paths,key=lambda p:p.parent.name=="qrels"):
            part=path.parent.name
            if part=="data":
                for row in read_rows(path,["image","query","image_filename"]+(["docId"] if name.startswith("docvqa") else [])):
                    f=row["image_filename"]
                    doc=None
                    if name=="shiftproject_test":
                        doc=Path(f).parent.name
                    if name.startswith("docvqa"):
                        doc=str(row["docId"])
                    if name.startswith("arxiv"):
                        doc=Path(f).stem.rsplit("_",1)[0]
                    if name.startswith("tat"):
                        doc=f
                    p=len(pages) if name=="shiftproject_test" else f
                    item=(doc,fingerprint(row,cache))
                    assert p not in pages or pages[p]==item
                    pages[p]=item
                    t=question(row["query"])
                    if t:
                        q=str(p) if name=="shiftproject_test" else str(len(queries))
                        queries[q]=(t,t)
                        links[q][p]=1
            elif part=="corpus":
                col=["doc_id"] if hr else (["doc-id"] if econ else [])
                for row in read_rows(path,[pid,"image"]+col):
                    p=row[pid]
                    doc=str(row[col[0]]) if col else (p.split("__")[0] if "Slide" in name else None)
                    pages[p]=(doc,fingerprint(row,cache))
            elif part=="queries":
                for row in read_rows(path,[qid,"query"]+(["language"] if hr else [])):
                    if hr and row["language"]!="english":
                        continue
                    t=question(row["query"])
                    q=str(row[qid])
                    queries[q]=(t,intents[q] if econ else t)
            elif part=="qrels":
                for row in read_rows(path,[qid,pid]+(["score"] if hr or econ else [])):
                    q=str(row[qid])
                    if q in queries:
                        links[q][row[pid]]=row.get("score",1)
        assert len(set(v[1]["rgb"] for v in pages.values()))==load(BAL/"collections.json")[name]["unique_rgb"]
        record(name,pages,queries,links)
    train_path=next(Path(config["shard_dir"]).glob("*.parquet"))
    old=load(Path(config["development_dir"])/"manifest.json")
    assert digest(train_path)==old["shard_sha256"]
    rows=list(read_rows(train_path,["image","query","image_filename","source"]))
    shard={i:(fingerprint(r,cache),question(r["query"]),r["image_filename"],r["source"]) for i,r in enumerate(rows)}
    del rows
    for name in ("calibration","development","reserve","train","dev","shard_pdf"):
        if name=="shard_pdf":
            docs={i:Path(v[2]).parent.name for i,v in shard.items() if v[3]=="pdf"}
        else:
            rows=old[name] if name in old else load(BAL/(name+".json"))
            docs={r["row"]:r.get("document",r.get("doc")) for r in rows}
        pages={shard[i][2] if name=="shard_pdf" else i:(d,shard[i][0]) for i,d in docs.items()}
        queries={str(i):(shard[i][1],)*2 for i in docs}
        links={str(i):{shard[i][2] if name=="shard_pdf" else i:1} for i in docs}
        record(name,pages,queries,links)
    train_sources={}
    for s in sorted(set(r[3] for r in shard.values())):
        sub=[r for r in shard.values() if r[3]==s]
        train_sources[s]=dict(rows=len(sub),filenames=len(set(r[2] for r in sub)),rgb=len(set(r[0]["rgb"] for r in sub)),
                              texts=len(set(r[1] for r in sub)))
    shared={f"{a} / {b}":len(v&w) for (a,v),(b,w) in combinations(all_images.items(),2) if v&w}
    save(out/"summary.json",dict(datasets=result,shard=train_sources,shared_rgb=shared,
        sha256={str(p):digest(p) for p in [Path(__file__),cache_file,train_path,ROOT/"verify-local/datasets.json"]}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
