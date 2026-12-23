"""Profile source-page competition without ranking or accessing held-out grades."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from training.prepare_pdf_development import question
from .dataset.external import fingerprint
from .dataset.fingerprints import read_rows
from .encode_economics import save
from .utils.files import digest, load

SPLIT = Path("runs/balanced-split")
SLIDE = "VisRAG-Ret-Test-SlideVQA"
SHIFT = "shiftproject_test"
HR = "vidore_v3_hr"


def profile(groups, links):
    """Count other candidate pages, with all positives excluded from competitors."""
    members = defaultdict(set)
    for p,g in groups.items():
        members[g].add(p)
    if not links or not all(ps and ps <= groups.keys() for ps in links.values()):
        raise ValueError("Invalid relevance mapping")
    other, spans, touched = [], [], set()
    for positives in links.values():
        docs = {groups[p] for p in positives}
        competitors = set().union(*(members[d] for d in docs)) - positives
        other.append(len(competitors))
        spans.append(len(docs))
        touched.update(positives)
    return dict(groups=len(members), pages=len(groups), questions=len(links),
                sizes=Counter(map(len,members.values())), positives=Counter(map(len,links.values())),
                labeled_pages=len(touched), source_count=Counter(spans),
                other_quantiles=np.quantile(other,[0,.25,.5,.75,1]).tolist(),
                at_least={n:sum(x>=n for x in other) for n in (1,5,10,50,100)})


def files():
    split = load(SPLIT/"summary.json")
    lock = SPLIT/"external-lock.json"
    inventory = Path("runs/verify-local/datasets.json")
    for p in [inventory, SPLIT/"development.json", SPLIT/"calibration.json", SPLIT/"collections.json"]:
        assert digest(p) == split["sha256"][p.as_posix()]
    paths, revisions = defaultdict(dict), {}
    hashes = load(lock)["external_inputs"]
    for item in load(inventory)["files"]:
        path = Path(item["path"])
        name = path.parts[-3]
        if name not in (HR,SHIFT,SLIDE):
            continue
        assert digest(path) == item["sha256"] == hashes[path.as_posix()]
        assert revisions.setdefault(name,item["revision"]) == item["revision"]
        assert path.parent.name not in paths[name]
        paths[name][path.parent.name] = path
    assert [len(paths[k]) for k in (SLIDE,SHIFT,HR)] == [3,1,4]
    return paths,revisions


def source_checks(cache, prior, fps, queries):
    previous = load(SPLIT/"collections.json")[prior]
    assert previous["unique_rgb"] == len({x["rgb"] for x in fps})
    assert previous["unique_questions"] == len(queries)
    results = {}
    for role in ["calibration","development"]:
        subset = load(SPLIT/(role+".json"))
        bits = {fp["rgb"]:int(fp["phash"],16) for fp in cache.values()}
        values = [bits[r["rgb"]] for r in subset]
        results[role] = dict(shared_questions=len(queries & {question(r["query"]) for r in subset}),
                             shared_rgb=len({x["rgb"] for x in fps} & {r["rgb"] for r in subset}),
                             min_hamming=min((v^int(x["phash"],16)).bit_count() for x in fps for v in values))
    return results


def slides(parts, cache):
    groups, fps, positions = {}, [], {}
    for row in read_rows(parts["corpus"], ["corpus-id","image"]):
        p = row["corpus-id"]
        assert p not in groups and p.count("__")==1
        groups[p] = p.split("__",1)[0]
        match = re.search(r"-(\d+)-1024\.jpg$",p)
        if match:
            positions[p] = int(match[1])
        fps.append(fingerprint(row,cache))
    queries = {r["query-id"]:question(r["query"]) for r in read_rows(parts["queries"],["query-id","query"])}
    links = defaultdict(set)
    for r in read_rows(parts["qrels"],["query-id","corpus-id","score"]):
        q,p = r["query-id"], r["corpus-id"]
        assert r["score"] == 1 and p not in links[q]
        links[q].add(p)
    assert links.keys()==queries.keys() and len(queries)==556 and len(groups)==1284
    assert sum(map(len,links.values()))==702
    info = profile(groups,links)
    info.update(id_contains_page=sum(any(p in q for p in ps) for q,ps in links.items()),
                position_parse_count=len(positions),
                unique_positions=len(set((groups[p],i) for p,i in positions.items())),
                single=profile(groups,{q:s for q,s in links.items() if len(s)==1}),
                multiple=profile(groups,{q:s for q,s in links.items() if len(s)>1}),
                overlap=source_checks(cache,SLIDE,fps,set(queries.values())))
    return info


def shift(parts, cache):
    groups, links, numbers, fps, texts = {}, {}, {}, [], set()
    for row in read_rows(parts["data"],["image_filename","query","image","page"]):
        pid = row["image_filename"]
        src = Path(pid).parent.name
        assert pid not in groups and src.endswith(".pdf")
        groups[pid] = src
        numbers[pid] = int(row["page"])
        fps.append(fingerprint(row,cache))
        if question(row["query"]):
            links[pid] = {pid}
            texts.add(question(row["query"]))
    assert len(groups)==1000 and len(links)==len(texts)==100
    info = profile(groups,links)
    counts = Counter(fp["rgb"] for fp in fps)
    info["annotated_duplicate_rgb"] = sum(counts[fp["rgb"]]>1 for p,fp in zip(groups,fps) if p in links)
    info["pages_without_question"] = len(groups)-len(links)
    info["per_report"] = sorted((n,sum(groups[q]==d for q in links)) for d,n in Counter(groups.values()).items())
    loc = {(g,numbers[p]) for p,g in groups.items()}
    info["unique_positions"] = len(loc)
    info["has_adjacent"] = sum(any((groups[q],numbers[q]+i) in loc for i in (-1,1)) for q in links)
    info["overlap"] = source_checks(cache,SHIFT,fps,texts)
    return info


def run(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(exist_ok=False,parents=True)
    paths,revisions = files()
    cache_path = Path("runs/image-audit/images.json")
    assert digest(cache_path)==load(SPLIT/"summary.json")["cache_sha256"]
    cache = load(cache_path)["fingerprints"]
    old = {r["row"]:r["doc"] for r in load(SPLIT/"development.json")}
    result = dict(command=sys.argv,revisions=revisions,implementation=digest(Path(__file__)),
        lock_sha256=digest(SPLIT/"external-lock.json"),
        training_subset=profile(old,{i:{i} for i in old}),
        slide=slides(paths[SLIDE],cache), shift=shift(paths[SHIFT],cache))
    # Only structural IDs and language flags. Never read relevance grades here.
    hr = paths[HR]
    c = pq.read_table(hr["corpus"],columns=["corpus_id","doc_id"]).to_pylist()
    q = pq.read_table(hr["queries"],columns=["query_id","language"]).to_pylist()
    pids = sorted(r["corpus_id"] for r in c)
    qids = sorted(r["query_id"] for r in q if r["language"]=="english")
    assert len(set(pids))==len(pids)==1110 and len(set(qids))==len(qids)==318
    assert len(set(r["doc_id"] for r in c))==14
    save(out/"ids.json",dict(pages=pids,queries=qids))
    result["hr"] = dict(pages=len(pids),questions=len(qids),per_report=sorted(Counter(r["doc_id"] for r in c).values()),
                        ids_sha256=digest(out/"ids.json"),outside=sum(i>=318 for i in qids))
    save(out/"audit.json",result)
    print(result["shift"],result["slide"]["positives"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
