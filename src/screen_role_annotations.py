"""Review annotation conflicts, text concentration and eligibility before image validation."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq

from .audit_training_isolation import normalize
from .audit_training_roles import key
from .encode_economics import save
from .utils.files import load, digest


def normalized_key(text):
    return " ".join(re.findall(r"\w+", normalize(text)))


def roles(pairs, group):
    pos, neg = defaultdict(set), defaultdict(set)
    for q, d, p, r, _ in pairs:
        q = group(q)
        pos[d, p].add(q)
        neg[d, r].add(q)
    strict, weak = [], []
    for k, positives in pos.items():
        n = len(neg[k]-positives)
        if min(len(positives), n) > 0:
            weak.append(k)
        if min(len(positives), n) >= 2:
            strict.append(k)
    per_doc = Counter(d for d, _ in strict)
    return dict(rows=len(pairs), docs=len({p[1] for p in pairs}), dual=len(weak),
                dual2=len(strict), dual2_documents=len(per_doc),
                peak=max(per_doc.values(), default=0),
                effective=len(strict)**2/sum(v*v for v in per_doc.values()) if strict else None), sorted(strict)


def audit(out, source, raw):
    out.mkdir(parents=True, exist_ok=False)
    old = load(source/"isolation.json")
    shard = next(Path(load("runs/reference-audit/inputs.json")["shard_dir"]).glob("*.parquet"))
    inputs = [source/"isolation.json", shard, Path(__file__), Path("src/audit_training_roles.py"),
              Path("src/audit_training_isolation.py")]
    assert digest(shard) == load("runs/role-coverage/summary.json")["sha256"][str(shard)]
    first = pq.read_table(shard, columns=["query","source"]).to_pylist()
    shard_text = {normalized_key(x["query"].splitlines()[0]) for x in first}
    previous = {}
    for sub in ("calibration","development","reserve"):
        f = Path("runs/balanced-split")/(sub+".json")
        inputs.append(f)
        previous[sub] = {normalized_key(x["query"]) for x in load(f)}
    data, docs_by_q = {}, defaultdict(set)
    for name, hash_value in old["inputs"].items():
        path = raw/(name+".jsonl")
        assert digest(path) == hash_value
        inputs.append(path)
        with path.open(encoding="utf-8-sig") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        assert len({x["query_id"] for x in rows}) == len(rows)
        pairs = []
        for row in rows:
            pos, = row["positive_passages"]
            neg, = row["negative_passages"]
            (doc, p), (source_doc, r) = key(pos), key(neg)
            assert p != r and doc == source_doc
            q = normalize(row["query"])
            assert normalized_key(q)
            docs_by_q[normalized_key(q)].add((name, doc))
            pairs.append((q,doc,p,r,row["query_id"]))
        data[name] = pairs
    mixed = [group for group in old["with_text_and_name_alerts"]["groups"]
             if len({s for s, _ in group}) > 1]
    avoid = {tuple(key) for group in mixed for key in group}
    cross = {q for q, ds in docs_by_q.items() if len({s for s, _ in ds}) > 1}
    summary = dict(mixed_documents=Counter(s for s, _ in avoid), normalized_cross_source=len(cross),
                   mixed_component_sizes=[len(g) for g in mixed], sources={})
    for name, pairs in data.items():
        pos, neg, references = defaultdict(set), defaultdict(set), defaultdict(list)
        for q,d,p,r,i in pairs:
            pos[d,q].add(p)
            neg[d,q].add(r)
            references[d,q].append(i)
        conflicts = {k for k in pos if pos[k] & neg[k]}
        ambiguous = {k for k in pos if len(pos[k])>1}
        alerts = []
        for d,q in sorted(conflicts|ambiguous):
            alerts.append(dict(doc=d, query_hash=sha256(q.encode()).hexdigest(),
                               ids=references[d,q], positives=sorted(pos[d,q]),
                               negatives=sorted(neg[d,q]), conflicts=sorted(pos[d,q]&neg[d,q])))
        safe = [row for row in pairs if (row[1],row[0]) not in conflicts]
        unique = [row for row in safe if (row[1],row[0]) not in ambiguous]
        single_doc = [row for row in unique if len(docs_by_q[normalized_key(row[0])]) == 1]
        clean = [row for row in single_doc if normalized_key(row[0]) not in shard_text]
        no_mixed = [x for x in clean if (name,x[1]) not in avoid]
        def template(q):
            return re.sub(r"\d+", "#", normalized_key(q))
        scenarios, ids = {}, {}
        for tag, rows, fn in [("original", pairs, str), ("without_conflicts", safe, str),
                              ("unique_positive_in_doc", unique, str), ("one_document_text", single_doc, str),
                              ("exclude_shard_text",clean,str), ("collapse_numeric",clean,template),
                              ("exclude_mixed_components",no_mixed,template)]:
            scenarios[tag], ids[tag] = roles(rows, fn)
        assert scenarios["original"]["dual2"] == old["sources"][name]["same_dual2_pages"]
        original_docs = Counter(d for _,d,_,_,_ in pairs)
        group_sizes = [sum(original_docs[d] for _,d in members)
                       for members in old["sources"][name]["with_text_links"]["groups"]]
        source_stats = dict(scenarios=scenarios, document_query_keys=len(pos), conflict_keys=len(conflicts),
             multi_positive_keys=len(ambiguous), conflicts=sum(len(pos[x]&neg[x]) for x in pos),
             affected_rows=sum(len(references[k]) for k in conflicts), affected_docs=len({k[0] for k in conflicts}),
             extra_identical_rows=len(pairs)-len({x[:4] for x in pairs}), max_rows_component=max(group_sizes),
             normalized_overlap_rows=sum(normalized_key(x[0]) in cross for x in pairs),
             shard_overlap_rows=sum(normalized_key(x[0]) in shard_text for x in pairs),
             prior_questions={k:sum(normalized_key(x[0]) in bank for x in pairs) for k,bank in previous.items()})
        summary["sources"][name] = source_stats
        keep = set(ids["collapse_numeric"])
        review = defaultdict(list)
        for q,d,p,r,i in clean:
            for slot in (p,r):
                if (d,slot) in keep:
                    review[d,slot].append(i)
        # Question IDs only. A later blinded review needs images and must hide role labels.
        save(out/(name+".json"),dict(alerts=alerts, scenario_pages=ids,
             review=[dict(doc=d, page=p, ids=sorted(v)) for (d,p),v in sorted(review.items())]))
    save(out/"summary.json",dict(command=sys.argv, hashes={str(f):digest(f) for f in inputs}, **summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("output", "source", "raw"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    audit(args.output, args.source, args.raw)
