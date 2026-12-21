"""Cache frozen ColPali outputs before index quantization, using local assets."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch

from .dataset.economics import read_manifest
from .models import check_model_snapshots, page_tokens, query_tokens
from .utils.files import check_snapshot, digest, load


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def sync_clock():
    torch.cuda.synchronize()
    return perf_counter()


def check_vectors(vectors):
    if vectors.shape[-1] != 128 or not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) == 0).any():
        raise ValueError("Invalid projected vectors")


@torch.inference_mode()
def encode(out):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load("configs/verification.json")
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPali, ColPaliProcessor
    import transformers

    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    recipe = load(cfg["model_initialization_from"])
    init = recipe["initialization"]
    upstream = subprocess.check_output(["git", "-C", cfg["upstream"], "rev-parse", "HEAD"], text=True).strip()
    reference = load("runs/reference-audit/audit.json")
    assert upstream == recipe["source_commit"] == reference["upstream"]
    data = Path(cfg["economics"])
    snapshots = check_model_snapshots(Path.cwd(), init)
    snapshots["economics"] = check_snapshot(data)
    assert snapshots == reference["snapshots"]
    inputs = load(cfg["reference_inputs"])
    _, ids, languages, _, _ = read_manifest(dict(inputs, economics=data))
    corpus, = (data / "corpus").glob("*.parquet")
    queries, = (data / "queries").glob("*.parquet")
    pages = sorted(pq.read_table(corpus, columns=["corpus-id", "image"]).to_pylist(),
                   key=lambda row: row["corpus-id"])
    questions = pq.read_table(queries, columns=["query-id", "query"]).to_pylist()
    assert [row["corpus-id"] for row in pages] == ids
    assert {str(row["query-id"]) for row in questions} == languages.keys()
    save(out / "ids.json", ids)
    torch.cuda.reset_peak_memory_stats()
    begin = sync_clock()
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"], local_files_only=True,
                                    torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"])
    model.requires_grad_(False).to("cuda").eval()
    vision = model.config.vision_config
    assert (vision.image_size, vision.patch_size) == (448, 14)
    loaded = sync_clock()
    print("Model ready", flush=True)
    page_array = np.empty((len(ids), 1024, 128), dtype=np.float32)
    for i in range(0, len(ids), 2):
        images = [Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") for r in pages[i:i+2]]
        batch = processor.process_images(images).to("cuda")
        assert tuple(batch.pixel_values.shape[-2:]) == (448, 448)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(**batch)
        x = page_tokens(raw, batch.input_ids, batch.attention_mask, model.config.image_token_index)
        check_vectors(x)
        page_array[i:i+len(images)] = x.cpu().numpy()
        if i % 50 == 0:
            print(f"Pages: {i+len(images)}/{len(ids)}", flush=True)
    pages_end = sync_clock()
    np.save(out / "pages.npy", page_array, allow_pickle=False)
    encoded = {}
    queries_start = sync_clock()
    for row in questions:
        batch = processor.process_queries([row["query"]], max_length=50).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(**batch)
        q = query_tokens(raw[0], batch.attention_mask[0])
        check_vectors(q)
        encoded[str(row["query-id"])] = q.cpu().numpy()
    queries_end = sync_clock()
    np.savez(out / "queries.npz", **encoded)
    files = {p.name: digest(p) for p in out.iterdir()}
    report = dict(command=sys.argv, snapshots=snapshots, upstream=upstream, sha256=files,
                  source={str(p): digest(p) for p in [Path("src/encode_economics.py"),
                          Path("src/models/colpali.py"), Path("configs/verification.json")]},
                  torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(), model_seconds=loaded-begin,
                  pages_seconds=pages_end-loaded, query_seconds=queries_end-queries_start,
                  pages=len(ids), queries=len(encoded), grid=[32, 32], page_batch=2, query_batch=1,
                  projection="bf16 sdpa, float32 cache", query_max_length_argument=50)
    save(out / "encoding.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    encode(parser.parse_args().output)
