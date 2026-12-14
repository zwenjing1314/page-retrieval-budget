"""Build the registered local development subset from one authenticated shard."""
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/ward128-development-20261204.json"


def document(filename):
    match = re.search(r"/([0-9a-f-]{36})\.pdf/page_\d+\.jpg$", filename)
    return match.group(1) if match else None


def question(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def main(shard, out):
    cfg = json.loads(CONFIG.read_text())
    with shard.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != cfg["sha256"]:
            raise ValueError("Original shard digest mismatch")
    out.mkdir(parents=True, exist_ok=False)
    fixture = ROOT / "data" / ("viewer-smoke-" + cfg["revision"]) / "manifest.json"
    excluded = json.loads(fixture.read_text(encoding="utf8"))["rows"]
    test = ROOT / "runs/data-split-audit-20261116-02/test-00000-of-00001.parquet.json"
    excluded += json.loads(test.read_text(encoding="utf8"))
    docs = {document(r["image_filename"]) for r in excluded}
    questions = {question(r["query"]) for r in excluded}
    parquet = pq.ParquetFile(shard)
    rows = parquet.read(columns=["source", "image_filename", "query"]).to_pylist()

    def order(i):
        row = rows[i]
        key = f"{cfg['seed']}|{row['image_filename']}|{row['query']}"
        return hashlib.sha256(key.encode()).hexdigest()

    # Read just the selected shard's encoded image column. Decode one page at a time.
    images = parquet.read(columns=["image"]).column("image")
    selected = []
    pixels = set()
    for i in sorted(range(len(rows)), key=order):
        row = rows[i]
        doc = document(row["image_filename"])
        query = question(row["query"])
        if row["source"] != "pdf" or not doc or doc in docs or not query or query in questions:
            continue
        payload = images[i].as_py()["bytes"]
        with Image.open(io.BytesIO(payload)) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if digest in pixels:
            continue
        docs.add(doc)
        questions.add(query)
        pixels.add(digest)
        path = out / f"row-{i}.image"
        path.write_bytes(payload)
        selected.append(dict(**row, document=doc, row=i, image=path.name,
                             sha256=hashlib.sha256(payload).hexdigest(), rgb_sha256=digest))
        if len(selected) == cfg["train"] + cfg["dev"]:
            break
    if len(selected) != cfg["train"] + cfg["dev"]:
        raise ValueError("Insufficient distinct records")
    manifest = dict(revision=cfg["revision"], shard_sha256=cfg["sha256"],
                    config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                    train=selected[:cfg["train"]], dev=selected[cfg["train"]:])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
