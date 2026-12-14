"""Read-only frozen Economics identity checks, reused without old poolers."""
from importlib.metadata import version
import json
from pathlib import Path
import pyarrow.parquet as pq
from prb_cache import CacheStore, digest
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/encoded-economics-v1"
BASES = {
    "single-stage full late-interaction MaxSim": "p2-formal-a-20261107-012250-612a76",
    "single-stage retrieval over experimental pooled vectors": "p2-formal-c-20261107-014210-68a2ce",
    "single-stage retrieval over ColPali-engine HierarchicalTokenPooler pooled vectors": "ac-semantic-eval-20261109-172244-5e9662",
}
def load(p): return json.loads(p.read_text(encoding="utf-8"))

def inputs(record):
    profile = load(CACHE / "profile.json")
    store = CacheStore(CACHE, profile, create=False)
    a = ROOT / "records" / next(iter(BASES.values()))
    ar = load(a / "report.json")
    assert ar["status"] == "PASS" and store.profile_hash == ar["cache_profile_sha256"]
    for rel, sha in profile["encoding_code_sha256"].items():
        assert digest(ROOT / rel.replace("\\", "/")) == sha
    for package, ver in profile["versions"].items(): assert version(package) == ver
    manifest = store.manifest()
    assert manifest["complete"] and not manifest["pending_directories"]
    assert manifest == load(a / "cache-manifest.json")
    mapping = load(a / "page-id-mapping.json")
    by_corpus = {str(x["corpus_id"]):x for x in mapping}
    by_point = {str(x["point_id"]):x for x in mapping}
    assert len(by_corpus) == len(by_point) == 452
    assert set(by_corpus) == set(profile["expected_page_ids"])
    pages = {}
    for pid in sorted(by_corpus, key=int):
        arrays, meta = store.read("pages", pid)
        assert meta["identity"]["corpus_id"] == pid and meta["identity"]["doc_id"] == by_corpus[pid]["doc_id"]
        pages[pid] = arrays["vectors"]
    data = ROOT / ("data/economics_reports_v2-" + profile["dataset_revision"])
    assert digest(data / "download-manifest.json") == profile["dataset_download_manifest_sha256"]
    corpus = pq.read_table(data / "corpus/test-00000-of-00001.parquet", columns=["corpus-id","doc-id"]).to_pylist()
    assert len(corpus)==452 and {str(x["corpus-id"]):x["doc-id"] for x in corpus} == {p:x["doc_id"] for p,x in by_corpus.items()}
    official = pq.read_table(data / "queries/test-00000-of-00001.parquet", columns=["query-id","query","language"]).to_pylist()
    assert len(official)==232 and {str(x["query-id"]) for x in official}==set(profile["expected_query_ids"])
    queries = {}
    for row in official:
        qid = str(row["query-id"])
        arrays, meta = store.read("queries", qid)
        assert meta["identity"]["text"]==row["query"] and meta["identity"]["language"]==row["language"]
        queries[qid] = arrays["vectors"]
    assert "0" in queries
    qrels = load(a / "qrels.json")
    qr = pq.read_table(data / "qrels/test-00000-of-00001.parquet", columns=["query-id","corpus-id","score"]).to_pylist()
    mapped = {q:{} for q in queries}
    for x in qr:
        mapped[str(x["query-id"])][str(by_corpus[str(x["corpus-id"])]["point_id"])] = x["score"]
    assert len(qr)==sum(map(len, mapped.values()))==3628 and qrels==mapped
    source_hashes = {}
    for name, folder in BASES.items():
        path = ROOT / "records" / folder
        rep = load(path / "report.json")
        assert rep["status"]=="PASS" and rep["completed_queries"]==232
        for fname, sha in rep.get("artifact_sha256", {}).items(): assert digest(path / fname)==sha
        source_hashes[name] = {p.name:digest(p) for p in path.iterdir() if p.name in {"report.json","per-query.tsv","rankings.json","rankings.jsonl","qrels.json"}}
    hcache = ROOT / "records/ac-semantic-full-cache-20261109-124408-721631"
    hm = load(hcache / "manifest.json")
    assert len(hm)==452 and {x["id"] for x in hm}==set(pages)
    for item in hm:
        assert item["source_vectors_sha256"]==digest(CACHE / "pages" / item["id"] / "vectors.npz")
        assert item["pooled_sha256"]==digest(hcache / "pages" / item["id"] / "vectors.npz")
    validation = dict(status="PASS", pages=452, queries=232, qrels=3628, query_zero=True,
                      all_id_sets_align=True, patch_shape=[1024,128], profile_sha256=store.profile_hash,
                      old_method_source_hashes=source_hashes, hierarchical_cache_manifest_sha256=digest(hcache / "manifest.json"))
    return pages, queries, qrels, mapping, official, validation, manifest
