"""Download only public primary-source metadata; no model or corpus payloads."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request
from datetime import datetime, timezone

URLS = {
    "light-paper-v1.html": "https://arxiv.org/html/2506.04997v1",
    "light-paper-latest.html": "https://arxiv.org/html/2506.04997",
    "github-light-search.json": "https://api.github.com/search/repositories?q=Light-ColPali",
    "github-title-search.json": "https://api.github.com/search/repositories?q=%22Storage-Efficient%22+retrieval",
    "hf-light-models.json": "https://huggingface.co/api/models?search=Light-ColPali",
    "colpali-train-metadata.json": "https://huggingface.co/api/datasets/vidore/colpali_train_set",
    "colpali-train-card.md": "https://huggingface.co/datasets/vidore/colpali_train_set/raw/main/README.md",
}

def main():
    root = Path(__file__).parent / "sources" / datetime.now(timezone.utc).strftime("audit-%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True, exist_ok=False)
    def fetch(item):
        name, url = item
        record = {"url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat()}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "page-retrieval-research-audit"})
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read()
                record.update(status=response.status, final_url=response.url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            (root / name).write_bytes(data)
        except Exception as exc:
            record["error"] = str(exc)
        return name, record
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(pool.map(fetch, URLS.items()))
    (root / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(root)
    print(json.dumps(records, indent=2))

if __name__ == "__main__":
    main()
