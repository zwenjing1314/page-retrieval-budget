"""Supplement the existing annotation audit with document and cross-source diagnostics."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import unicodedata

from . import audit_training_roles as roles
from .utils.files import digest, load


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def token(text):
    return sha256(text.encode()).hexdigest()


def components(docs, bags):
    """Source-qualified IDs. Only explicit edges merge components."""
    parent = {d: d for d in docs}

    def find(d):
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d
    for bag in bags:
        roots = {find(d) for d in bag}
        if roots:
            root = min(roots)
            for d in roots:
                parent[d] = root
    parts = defaultdict(list)
    for d in sorted(parent):
        parts[find(d)].append(d)
    groups = sorted(parts.values(), key=lambda g: (-len(g), g))
    return dict(count=len(groups), largest=len(groups[0]) if groups else 0,
                mixed_source_groups=sum(len({s for s, _ in g}) > 1 for g in groups),
                groups=groups)


def analyze(sources):
    docs, text, names, templates = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    linked, summary, per_doc, seen = [], {}, [], {}
    for source, result in sources.items():
        pages, pos_docs = defaultdict(list), set()
        questions, page_keys, doc_keys = set(), set(), set()
        for p in result["pages"]:
            pages[p["doc"]].append(p)
        for row in result["rows"]:
            q = normalize(row["query"])
            positive = {roles.key(p) for p in row["positive_passages"]}
            negative = {roles.key(p) for p in row["negative_passages"]}
            if not positive:
                continue
            labels = {(source, d) for d, _ in positive}
            pos_docs.update(labels)
            linked.append(labels)
            h = token(q)
            questions.add(h)
            text[h].update(labels)
            # A diagnostic for numeric templates, never an automatic intent link.
            templates[token(re.sub(r"\d+", "#", q))].add(h)
            for d in labels:
                docs[d].add(h)
            for d, i in positive | negative:
                name = normalize(d).replace("\\", "/")
                names[name].add((source, d))
                doc_keys.add(name)
                page_keys.add((name, normalize(i)))
        seen[source] = questions, doc_keys, page_keys
        entries = []
        for d, group in sorted(pages.items()):
            def count(field, k):
                return sum(min(x["positive_texts"], x[field]) >= k for x in group)
            entries.append(dict(source=source, document=d, positive_texts=len(docs.get((source, d), ())),
                                pages_mentioned=len(group), dual=count("distinct_negative_texts", 1),
                                dual2=count("distinct_negative_texts", 2),
                                same_dual2=count("same_document_negative_texts", 2)))
        per_doc.extend(entries)
        sizes = [d["dual2"] for d in entries]
        total = sum(sizes)
        summary[source] = dict(positive_documents=len(pos_docs), mentioned_documents=len(entries),
                               dual_documents=sum(bool(d["dual"]) for d in entries),
                               dual2_documents=sum(bool(n) for n in sizes),
                               same_dual2_documents=sum(bool(d["same_dual2"]) for d in entries),
                               same_dual2_pages=sum(d["same_dual2"] for d in entries),
                               largest_dual2_share=max(sizes)/total if total else None,
                               effective_documents=total**2/sum(n*n for n in sizes) if total else None,
                               by_positive_links=components(pos_docs, [g for g in linked if g and next(iter(g))[0] == source]),
                               with_text_links=components(pos_docs, [g & pos_docs for g in text.values()]))
    overlaps = []
    for a, b in combinations(seen, 2):
        overlap = [len(x & y) for x, y in zip(seen[a], seen[b])]
        overlaps.append(dict(sources=[a, b], question_keys=overlap[0], document_keys=overlap[1],
                             document_page_keys=overlap[2]))
    # Negative references are discarded and re-mined inside each split. They do not link documents.
    same_names = [v & docs.keys() for v in names.values() if len(v) > 1]
    return dict(sources=summary, overlap=overlaps, documents=per_doc,
                positive_links_only=components(docs, linked),
                with_text_and_name_alerts=components(docs, linked + list(text.values()) + same_names),
                shared_names={token(k): sorted(v) for k, v in names.items() if len(v) > 1},
                shared_texts={h: sorted(v) for h, v in text.items() if len(v) > 1},
                numeric_templates={h: sorted(v) for h, v in templates.items() if len(v) > 1})


def run(out, paths):
    if not paths or len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Provide distinct sources")
    if any(not p.is_file() or not p.stat().st_size for p in paths):
        raise ValueError("Missing or empty annotation")
    out.mkdir(parents=True, exist_ok=False)
    roles.run(out / "original", paths)
    sources = {}
    for p in paths:
        result = load(out / "original" / (p.stem + ".json"))
        with p.open(encoding="utf-8-sig") as stream:
            result["rows"] = [json.loads(line) for line in stream if line.strip()]
        if (not result["rows"] or digest(p) != result["input_sha256"]
                or len(result["rows"]) != result["summary"]["rows"]):
            raise ValueError("Empty or changed input")
        sources[p.stem] = result
    data = analyze(sources)
    for s, d in data["sources"].items():
        rows = [r for r in data["documents"] if r["source"] == s]
        for key, original in (("dual", "dual"), ("dual2", "dual_two")):
            if sum(r[key] for r in rows) != sources[s]["summary"][original]:
                raise ValueError("Inconsistent aggregate")
    roles.save(out / "isolation.json", dict(command=sys.argv, source=digest(Path(__file__)),
               original=digest(Path(roles.__file__)), inputs={s: r["input_sha256"] for s, r in sources.items()},
               **data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.output, args.files)
