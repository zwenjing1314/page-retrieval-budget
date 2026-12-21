"""Build document-disjoint calibration and development sets from a verified shard."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

from training.prepare_pdf_development import document, question
from .dataset.external import audit_collections, fingerprint
from .dataset.fingerprints import pixels, read_rows
from .utils.files import digest, load


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)


def conflicts(items, radius):
    """Connect whole documents by matching text or perceptual image fingerprints."""
    parents = {r["doc"]: r["doc"] for r in items}

    def root(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    edges = []
    for a, b in combinations(items, 2):
        if a["doc"] == b["doc"]:
            continue
        distance = (a["hash"] ^ b["hash"]).bit_count()
        if a["key"] == b["key"] or distance <= radius or a["rgb"] == b["rgb"]:
            left, right = sorted((root(a["doc"]), root(b["doc"])))
            parents[right] = left
            edges.append(dict(rows=[a["row"], b["row"]], distance=distance,
                              identical_text=a["key"] == b["key"], identical_rgb=a["rgb"] == b["rgb"]))
    return {doc: root(doc) for doc in parents}, edges


def partition(items, cfg, seed):
    groups, edges = conflicts(items, cfg["max_hamming_distance"])
    components = defaultdict(list)
    for row in items:
        components[groups[row["doc"]]].append(row)
    order = lambda x: sha256(f"{seed}|{x}".encode()).hexdigest()
    a, b = cfg["calibration_per_topic"], cfg["development_per_topic"]
    counts = Counter()
    selected = {"calibration": [], "development": [], "reserve": []}
    decisions = []
    for group in sorted(components, key=order):
        members = components[group]
        eligible = [r for r in members if r["row"] not in cfg["context_dependent_query_rows"]]
        reason = sorted({cause for r in members for cause in r["blocked"]})
        if not eligible:
            reason.append("no_anchored_question")
        chosen = None
        role = "excluded"
        if not reason:
            chosen = min(eligible, key=lambda r: order(r["row"]))
            topic = chosen["topic"]
            n = counts[topic]
            role = "calibration" if n < a else "development" if n < a+b else "reserve"
            counts[topic] += 1
            selected[role].append(dict(group=group, **{k: chosen[k] for k in
                ("doc", "row", "topic", "image_filename", "query", "rgb")}))
        for r in members:
            why = reason if reason else ([] if r is chosen else [
                "context_dependent" if r not in eligible else "other_row_in_group"])
            decisions.append(dict(row=r["row"], doc=r["doc"], group=group, topic=r["topic"],
                                  status=role if r is chosen else "excluded", reasons=why))
    return selected, decisions, edges, counts


def lexical_checks(rows, indices):
    """Screen possible ambiguity using query text and development answers only."""
    stop = set(("the and for from how with what which when who does are that this those these their "
                "mention mentioned given some information following text about according image page "
                "have can provided report document different there purpose example into has were was").split())
    def words(s):
        return set(re.findall(r"\w{3,}", question(s))) - stop
    pairs = []
    for a, b in combinations(indices, 2):
        qa, qb = words(rows[a]["query"]), words(rows[b]["query"])
        aa, ab = rows[a]["answer"] or [], rows[b]["answer"] or []
        common = {question(x) for x in aa} & {question(x) for x in ab}
        common = {x for x in common if len(x) >= 4}
        overlap = len(qa & qb) / max(1, len(qa | qb))
        if common or overlap >= 0.25:
            pairs.append(dict(rows=[a,b], shared_answers=len(common), query_jaccard=overlap))
    return pairs


def run(output, cache_path):
    cfg = load("configs/document_split.json")
    protocol = Path("runs/reference-audit/protocol.json")
    if digest(protocol) != load(protocol.parent / "audit.json")["protocol_sha256"]:
        raise ValueError("Protocol digest mismatch")
    seed = load(protocol)["split_seed"]
    source = load("runs/reference-audit/inputs.json")
    spec = load(source["development_source_config"])
    shard = Path(source["shard_dir"]) / spec["shard"]
    if digest(shard) != cfg["shard_sha256"] or spec["sha256"] != cfg["shard_sha256"]:
        raise ValueError("Invalid source shard for row annotations")
    output.mkdir(exist_ok=False, parents=True)
    cache = load(cache_path)["fingerprints"]
    historical = load(Path(source["development_dir"]) / "manifest.json")
    previous = historical["train"] + historical["dev"]
    fixture = Path("training/data") / ("viewer-smoke-" + spec["revision"])
    smoke = load(fixture / "manifest.json")["rows"]
    excluded = previous + smoke + load(source["test_rows"])
    old_docs = {document(r["image_filename"]) for r in excluded}
    old_queries = {question(r["query"]) for r in excluded}
    old_files = {r["image_filename"] for r in excluded}
    rows = []
    for i, row in enumerate(read_rows(shard, ["source", "image_filename", "image", "query", "answer"])):
        fp = fingerprint(row, cache)
        del row["image"]
        name = row["image_filename"]
        rows.append(dict(row, row=i, key=question(row["query"]), doc=document(name),
                         rgb=fp["rgb"], hash=int(fp["phash"], 16)))
    if any(rows[r["row"]]["rgb"] != r["rgb_sha256"] for r in previous):
        raise ValueError("Historical RGB mismatch")
    old_hashes = {rows[r["row"]]["hash"] for r in previous}
    old_hashes.update(int(pixels((fixture / r["image"]).read_bytes())["phash"],16) for r in smoke)
    candidates, rejected = [], []
    for r in rows:
        if r["source"] != "pdf":
            continue
        if not r["doc"] or r["doc"] in old_docs or not r["key"] or r["key"] in old_queries or r["image_filename"] in old_files:
            rejected.append(dict(row=r["row"], status="excluded", doc=r["doc"], reasons=["prior_id_or_text"]))
            continue
        r["topic"] = Path(r["image_filename"]).parts[-3]
        r["blocked"] = []
        if any((r["hash"] ^ v).bit_count() <= cfg["max_hamming_distance"] for v in old_hashes):
            r["blocked"].append("historical_image")
        candidates.append(r)
    if set(cfg["context_dependent_query_rows"]) - {r["row"] for r in candidates}:
        raise ValueError("Review rows must refer to eligible PDFs")
    collections = audit_collections(cache)
    audit = {}
    for name, (stats, images, queries) in collections.items():
        stats["shared_rgb_with_shard"] = len(images.keys() & {r["rgb"] for r in rows})
        stats["shared_text_with_shard"] = len(queries & {r["key"] for r in rows})
        stats["shared_rgb_with_history"] = len(images.keys() & {r["rgb_sha256"] for r in previous})
        stats["shared_text_with_history"] = len(queries & old_queries)
        hits = Counter()
        for r in candidates:
            if r["key"] in queries:
                hits["text"] += 1
                r["blocked"].append("external_text")
            if r["rgb"] in images:
                hits["rgb"] += 1
                r["blocked"].append("external_rgb")
            elif any((r["hash"] ^ v).bit_count() <= cfg["max_hamming_distance"] for v in images.values()):
                hits["near"] += 1
                r["blocked"].append("external_near_image")
        stats["candidate_row_matches"] = hits
        audit[name] = stats
    selected, decisions, edges, counts = partition(candidates, cfg, seed)
    save(output / "collections.json", audit)
    save(output / "decisions.json", sorted(rejected + decisions, key=lambda x: x["row"]))
    save(output / "connections.json", edges)
    if len(counts) != 4 or min(counts.values()) < cfg["calibration_per_topic"] + cfg["development_per_topic"]:
        raise ValueError(f"Insufficient groups: {counts}")
    dev = selected["development"]
    used = selected["calibration"] + dev
    for k in ("doc", "rgb", "group"):
        if len({r[k] for r in used}) != len(used):
            raise ValueError(f"Duplicate {k}")
    checks = lexical_checks(rows, [r["row"] for r in dev])
    save(output / "review.json", checks)
    for role, items in selected.items():
        save(output / f"{role}.json", items)
    summary = dict(command=sys.argv, source=shard.as_posix(), source_revision=spec["revision"], seed=seed,
                   source_sha256=cfg["shard_sha256"], cache_sha256=digest(cache_path),
                   inspected_pdf_rows=len(rejected)+len(candidates), candidates=len(candidates),
                   candidate_documents=len({r["doc"] for r in candidates}), eligible_groups=counts,
                   excluded=Counter(k for d in decisions for k in d["reasons"]),
                   connected_pairs=len(edges), possible_ambiguities=len(checks),
                   by_topic={k:Counter(r["topic"] for r in v) for k,v in selected.items()},
                   same_topic_other_pages={k:v-1 for k,v in Counter(r["topic"] for r in dev).items()})
    print(json.dumps(summary,indent=2))
    summary["sha256"] = {p.as_posix():digest(p) for p in [
        *sorted(output.glob("*.json")),Path("configs/document_split.json"),protocol,Path(__file__).relative_to(Path.cwd()),
        Path("src/dataset/external.py"),Path("src/dataset/fingerprints.py"),Path("runs/verify-local/datasets.json")]}
    save(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("runs/image-audit/images.json"))
    args = parser.parse_args()
    run(args.output, args.cache)
