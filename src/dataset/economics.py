"""Check ID coverage and translated-query grouping in the Economics snapshot."""
from pathlib import Path

import pyarrow.parquet as pq

from ..utils.files import load


def read_manifest(cfg):
    data = Path(cfg["economics"])
    corpus_file, = (data / "corpus").glob("*.parquet")
    query_file, = (data / "queries").glob("*.parquet")
    corpus = pq.read_table(corpus_file, columns=["corpus-id", "doc-id"]).to_pylist()
    ids = sorted(row["corpus-id"] for row in corpus)
    assert len(ids) == len(set(ids)) == 452
    languages = {str(row["query-id"]): row["language"] for row in
                 pq.read_table(query_file, columns=["query-id", "language"]).to_pylist()}
    groups = load(cfg["intent_mapping"])
    entries = [(str(q), lang) for g in groups for lang, q in g["query_ids"].items()]
    assert len(groups) == 58 and len(entries) == len(languages) == 232 and dict(entries) == languages
    labels_file, = (data / "qrels").glob("*.parquet")
    labels = pq.read_table(labels_file, columns=["query-id", "corpus-id"]).to_pylist()
    assert len(labels) == len({(r["query-id"], r["corpus-id"]) for r in labels}) == 3628
    assert {r["corpus-id"] for r in labels} <= set(ids)
    assert {str(r["query-id"]) for r in labels} == set(languages)
    return corpus, ids, languages, groups, len(labels)
