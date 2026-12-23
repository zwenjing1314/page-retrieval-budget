"""Recompute single-page metrics and distinguish report misses from page misses."""
import argparse
from collections import Counter
from math import log2
from pathlib import Path
import sys

import numpy as np

from .audit_collections import SHIFT, files
from .dataset.fingerprints import read_rows
from .encode_economics import save
from .utils.files import digest, load


def audit(out,root):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(parents=True,exist_ok=False)
    data = list(read_rows(files()[0][SHIFT]["data"],["query","page","image_filename"]))
    queries = {str(i) for i,r in enumerate(data) if (r["query"] or "").strip()}
    docs = [Path(r["image_filename"]).parent.name for r in data]
    stats = load(root/"summary.json")
    result = {}
    ranks = {}
    for name in ("full","ward128"):
        file = root/(name+"-rankings.json")
        meta = stats["methods"][name]
        assert digest(file)==meta["rankings_sha256"]
        rows = load(file)
        assert set(rows)==queries
        summary = Counter()
        ranks[name] = {}
        for q,row in rows.items():
            order = row["full_order"]
            assert sorted(order)==list(range(len(data))) and order[:100]==row["top100"]
            pid = int(q)
            rank = order.index(pid)+1
            assert rank==row["first_hit"]
            expected = {f"Recall@{k}":float(rank<=k) for k in (5,10,100)}
            expected.update({f"nDCG@{k}":1/log2(rank+1) if rank<=k else 0 for k in (5,10)})
            assert all(abs(row["metrics"][m]-v)<1e-12 for m,v in expected.items())
            same = sum(docs[j]==docs[pid] for j in order[:5])
            state = "hit" if rank==1 else "same_report" if docs[order[0]]==docs[pid] else "other_report"
            summary[state]+=1
            summary["missed_top5_all_same_report"]+=int(rank>5 and same==5)
            ranks[name][q] = dict(rank=rank, same_report_top5=same, page=int(data[pid]["page"]))
        for m,v in meta["mean"].items():
            assert abs(v-np.mean([r["metrics"][m] for r in rows.values()]))<1e-12
        result[name]=summary
    exits = {q:dict(full=ranks["full"][q],ward128=ranks["ward128"][q]) for q in sorted(queries,key=int)
             if ranks["full"][q]["rank"]<=5<ranks["ward128"][q]["rank"]}
    assert len(exits)==stats["contrasts"]["ward128_minus_full"]["exited"]
    save(out/"audit.json",dict(command=sys.argv,source=digest(Path(__file__)),summary=digest(root/"summary.json"),
                                first=result,exits=exits))
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    audit(args.output,args.root)
