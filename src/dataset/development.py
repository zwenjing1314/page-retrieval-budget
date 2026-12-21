"""Count candidate documents after the existing training and test exclusions."""
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from training.prepare_pdf_development import document, question
from ..utils.files import digest, load


def inspect_shard(paths, root):
    config = load(paths["development_source_config"])
    shard = paths["shard_dir"] / config["shard"]
    assert digest(shard) == config["sha256"]
    old = paths["development_dir"]
    historical = load(old / "manifest.json")
    previous = historical["train"] + historical["dev"]
    assert len(previous) == len({r["document"] for r in previous}) == 144
    for row in previous:
        assert digest(old / row["image"]) == row["sha256"]
    excluded = previous + load(root / f"training/data/viewer-smoke-{config['revision']}/manifest.json")["rows"]
    excluded += load(paths["test_rows"])
    docs = {document(row["image_filename"]) for row in excluded}
    queries = {question(row["query"]) for row in excluded}
    rows = pq.read_table(shard, columns=["source", "image_filename", "query"]).to_pylist()
    candidates = {}
    for row in rows:
        filename = row["image_filename"]
        doc = document(filename)
        query = question(row["query"])
        if row["source"] == "pdf" and doc and doc not in docs and query and query not in queries:
            candidates.setdefault(doc, Path(filename).parts[-3])
    return dict(shard=str(shard.relative_to(root)), sha256=config["sha256"], sources=Counter(r["source"] for r in rows),
                rows=len(rows), historical_images_checked=len(previous), eligible_doc_upper_bound=len(candidates),
                topics_before_pixel_and_intent_checks=Counter(candidates.values()))
