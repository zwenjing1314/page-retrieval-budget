"""Bounded public model-card/source reads; no weights, credentials or corpus."""
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCES = {
    "colpali-v1.3-card.md": "https://huggingface.co/vidore/colpali-v1.3/raw/b5c6dd62125326e6f0b540c1f7b36e901cdc0a11/README.md",
    "pt-base-card.md": "https://huggingface.co/vidore/colpaligemma-3b-pt-448-base/raw/30ab955d073de4a91dc5a288e8c97226647e3e5a/README.md",
    "original-colpali-card.md": "https://huggingface.co/vidore/colpali/raw/main/README.md",
    "paper-date-commit.json": "https://api.github.com/repos/illuin-tech/colpali/commits?until=2025-06-05T23:59:59Z&per_page=1",
    "observed-head-readme.md": "https://raw.githubusercontent.com/illuin-tech/colpali/97487f8871ff4d5d2284411fe61bdcd2cfe99894/README.md",
    "observed-head-pooler.py": "https://raw.githubusercontent.com/illuin-tech/colpali/97487f8871ff4d5d2284411fe61bdcd2cfe99894/colpali_engine/compression/token_pooling/hierarchical_token_pooling.py",
}

def main():
    out = Path(__file__).parent / "sources" / datetime.now(timezone.utc).strftime("lineage-%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    def fetch(item):
        name, url = item
        record = dict(url=url, retrieved_utc=datetime.now(timezone.utc).isoformat())
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "page-retrieval-research-audit"})
            with urllib.request.urlopen(req, timeout=25) as response:
                data = response.read(2_000_001)
                if len(data) > 2_000_000:
                    raise ValueError("Metadata size limit exceeded")
                record.update(status=response.status, final_url=response.url,
                              bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            (out / name).write_bytes(data)
        except Exception as exc:
            record["error"] = str(exc)
        return name, record
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        records = dict(pool.map(fetch, SOURCES.items()))
    (out / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(out)
    print(json.dumps(records, indent=2))

if __name__ == "__main__":
    main()
