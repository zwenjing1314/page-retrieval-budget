"""Audit page and query identifiers. Do not export held-out relevance pairs."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from training.prepare_pdf_development import question
from .fingerprints import read_rows
from ..utils.files import digest, load


def fingerprint(row, cache):
    return cache[sha256(row["image"]["bytes"]).hexdigest()]


def catalog(files, cache):
    """Return aggregate checks and private matching keys for a single corpus."""
    pages, queries, names = {}, {}, defaultdict(set)
    links = defaultdict(set)
    languages, licenses, signatures = {}, Counter(), {}
    doc_ids, doc_refs = set(), set()
    inline = files[0].parent.name == "data"
    total = blank = pairs = 0
    for path in sorted(files):
        part = path.parent.name
        hr = path.parts[-3] == "vidore_v3_hr"
        qid, pid = ("query_id", "corpus_id") if hr else ("query-id", "corpus-id")
        if part == "data":
            for row in read_rows(path, ["image", "query", "image_filename"]):
                fp = fingerprint(row, cache)
                page = fp["rgb"]
                pages[page] = fp
                names[row["image_filename"]].add(page)
                query = question(row["query"])
                if query:
                    queries[total] = query
                    links[total].add(page)
                    pairs += 1
                else:
                    blank += 1
                total += 1
        elif part == "corpus":
            for row in read_rows(path, [pid, "image"] + (["doc_id"] if hr else [])):
                if row[pid] is None or row[pid] in pages:
                    raise ValueError(f"Missing or repeated page ID in {path}")
                pages[row[pid]] = fingerprint(row, cache)
                if hr:
                    doc_refs.add(row["doc_id"])
                total += 1
        elif part == "queries":
            for row in read_rows(path, [qid, "query"] + (["language", "query_types", "content_type"] if hr else [])):
                if row[qid] is None or row[qid] in queries:
                    raise ValueError(f"Missing or repeated query ID in {path}")
                queries[row[qid]] = question(row["query"])
                blank += not queries[row[qid]]
                if hr:
                    languages[row[qid]] = row["language"]
                    signatures[row[qid]] = (row["query_types"], row["content_type"])
        elif part == "qrels":
            for row in read_rows(path, [qid, pid]):
                links[row[qid]].add(row[pid])
                pairs += 1
        elif part == "documents_metadata":
            for row in read_rows(path, ["doc_id", "license"]):
                doc_ids.add(row["doc_id"])
                licenses[row["license"]] += 1
        else:
            raise ValueError(path)
    if not pages or not queries or not links:
        raise ValueError("Missing corpus, queries or links")
    images = {v["rgb"]: int(v["phash"], 16) for v in pages.values()}
    stats = dict(layout="inline" if inline else "separate", image_rows=total, page_keys=len(pages),
                 unique_rgb=len(images), filenames=len(names), names_with_multiple_images=sum(
                     len(ids) > 1 for ids in names.values()), query_rows=len(queries), blank=blank,
                 unique_questions=len(set(queries.values())), link_rows=pairs,
                 repeated_links=pairs - sum(map(len, links.values())),
                 unlinked_queries=len(queries.keys() - links.keys()),
                 unknown_queries=len(links.keys() - queries.keys()),
                 unknown_pages=len(set().union(*links.values()) - pages.keys()))
    if languages:
        ordered = defaultdict(list)
        for i in sorted(languages):
            ordered[languages[i]].append(i)
        english = ordered["english"]
        groups = list(zip(*ordered.values(), strict=True))
        partial = Counter(frozenset(links[i]) for i in english)
        stats.update(languages=Counter(languages.values()), documents=len(doc_ids),
                     unmapped_documents=len(doc_refs ^ doc_ids), licenses=licenses,
                     matches_by_language_order=sum(all(links[i] == links[g[0]] for i in g) for g in groups),
                     matches_by_query_types=sum(all(signatures[i] == signatures[g[0]] for i in g) for g in groups),
                     ambiguous_english_links=sum(v for v in partial.values() if v > 1),
                     english_outside_first_block=sum(i >= len(english) for i in english))
    return stats, images, set(queries.values()) - {""}


def audit_collections(cache):
    sources = defaultdict(list)
    for item in load("runs/verify-local/datasets.json")["files"]:
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(path)
        sources[path.parts[-3]].append(path)
    econ = Path(load("configs/verification.json")["economics"])
    sources["economics"] = [p for part in ("corpus", "queries", "qrels")
                            for p in (econ / part).glob("*.parquet")]
    return {name: catalog(paths, cache) for name, paths in sources.items()}
