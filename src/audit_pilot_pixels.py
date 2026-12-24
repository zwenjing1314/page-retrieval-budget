"""Read images only. Cross-check RGB and perceptual hashes without question or role access."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from .dataset.fingerprints import pixels, read_rows
from .utils.files import digest, load


def save(path, value):
    with path.open("x",encoding="utf8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)


def close_pairs(a,b,within=False):
    x = np.array([int(p["phash"],16) for p in a],np.uint64)
    y = x if within else np.array([int(p["phash"],16) for p in b],np.uint64)
    for i,u in enumerate(x):
        distances = np.bitwise_count(y^u)
        for j in np.flatnonzero(distances<=6):
            if within and j<=i:
                continue
            yield i,int(j),int(distances[j]),a[i]["rgb"]==b[j]["rgb"]


def run(out):
    root = Path("runs")
    path = Path("data/raw/MMDocIR/MMDocIR_Train_Dataset/parquet/MP-DocVQA_filter.parquet")
    intake = root/"mmdocir-image-intake/summary.json"
    old = root/"image-audit/images.json"
    assert digest(path)==load(intake)["sha256"]
    assert digest(old)==load(root/"balanced-split/summary.json")["cache_sha256"]
    out.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__),Path("src/dataset/fingerprints.py"),intake,old]
    pages = []
    pf = pq.ParquetFile(path,memory_map=True,pre_buffer=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pf.iter_batches(batch_size=32,columns=["file_name","page","image"],use_threads=False):
            rows = batch.to_pylist()
            for r,fp in zip(rows,pool.map(pixels,[r["image"] for r in rows])):
                pages.append(dict(doc=r["file_name"],page=r["page"],image=sha256(r["image"]).hexdigest(),**fp))
            if len(pages)%512==0:
                print("Decoded",len(pages),flush=True)
    assert len(pages)==len({(x["doc"],x["page"]) for x in pages})==load(intake)["pages"]
    save(out/"pages.json",pages)
    close = list(close_pairs(pages,pages,True))
    save(out/"neighbors.json",close)
    report = dict(command=sys.argv,parquet_sha256=load(intake)["sha256"],pages=len(pages),
                  unique_rgb=len({p["rgb"] for p in pages}),exact_pairs=sum(e for i,j,d,e in close),
                  near_only_pairs=sum(not e for i,j,d,e in close),
                  exact_cross_docs=sum(e and pages[i]["doc"]!=pages[j]["doc"] for i,j,d,e in close),
                  near_cross_docs=sum(not e and pages[i]["doc"]!=pages[j]["doc"] for i,j,d,e in close),
                  distance_counts=Counter(d for i,j,d,e in close),other={})
    bank = load(old)
    groups = defaultdict(set)
    for path,n in bank["counts"].items():
        name = "first_shard" if path.startswith("training/") else Path(path).parts[-3]
        size = 0
        for row in read_rows(Path(path),["image"]):
            h = sha256(row["image"]["bytes"]).hexdigest()
            assert h in bank["fingerprints"]
            groups[name].add(h)
            size += 1
        assert size==n
    by_rgb = {v["rgb"]:h for h,v in bank["fingerprints"].items()}
    for name in ["calibration","development","reserve"]:
        f = root/"balanced-split"/(name+".json")
        files.append(f)
        groups[name] = {by_rgb[x["rgb"]] for x in load(f)}
    related = {}
    for name,hashes in groups.items():
        keys = sorted(hashes)
        fps = [bank["fingerprints"][h] for h in keys]
        hits = [(i,keys[j],d,e) for i,j,d,e in close_pairs(pages,fps)]
        related[name] = hits
        report["other"][name] = dict(exact_pages=len({i for i,h,d,e in hits if e}),
                                     near_or_exact_pages=len({i for i,h,d,e in hits}))
    save(out/"other.json",related)
    files += [out/n for n in ["pages.json","neighbors.json","other.json"]]
    report["hashes"] = {str(f):digest(f) for f in files}
    save(out/"summary.json",report)
    print({k:v for k,v in report.items() if k!="hashes"})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
