"""Build a local image fingerprint cache without reading queries or judgments."""
import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.fft import dctn

from ..utils.files import digest, load


def pixels(payload):
    with Image.open(io.BytesIO(payload)) as source:
        rgb = source.convert("RGB")
        key = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        small = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        low = dctn(np.asarray(small, dtype=float), norm="ortho")[:8, :8]
        bits = np.packbits(low > np.median(low)).tobytes().hex()
        return dict(rgb=key, phash=bits)


def read_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def image_sources():
    paths = load("runs/reference-audit/inputs.json")
    cfg = load(paths["development_source_config"])
    train = Path(paths["shard_dir"]) / cfg["shard"]
    if digest(train) != cfg["sha256"]:
        raise ValueError(train)
    yield train
    economics = Path(load("configs/verification.json")["economics"])
    yield from sorted((economics / "corpus").glob("*.parquet"))
    for item in load("runs/verify-local/datasets.json")["files"]:
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(path)
        if "image" in item["columns"]:
            yield path


def build(out):
    out.mkdir(exist_ok=False, parents=True)
    cache = {}
    counts = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in image_sources():
            count = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
                unique = {}
                for row in batch.to_pylist():
                    data = row["image"]["bytes"]
                    key = sha256(data).hexdigest()
                    if key not in cache:
                        unique[key] = data
                    count += 1
                cache.update(zip(unique, pool.map(pixels, unique.values())))
            counts[path.as_posix()] = count
            print(path, count, len(cache), flush=True)
    with (out / "images.json").open("x", encoding="utf8") as stream:
        json.dump(dict(counts=counts, fingerprints=cache), stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
