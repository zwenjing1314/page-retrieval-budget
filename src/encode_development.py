"""Verify the held-out page pairs and encode them with the frozen local adapter."""
import argparse
from collections import Counter
import io
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from .dataset.fingerprints import pixels, read_rows
from .encode_calibration import normalized
from .encode_economics import check_vectors, save, sync_clock
from .models import check_model_snapshots, page_tokens, query_tokens
from .utils.files import digest, load

SPLIT = Path("runs/balanced-split")


def manifests():
    summary = load(SPLIT / "summary.json")
    source = Path(summary["source"])
    assert digest(source) == summary["source_sha256"] == load("configs/document_split.json")["shard_sha256"]
    parts = []
    for name in ("development", "calibration"):
        path = SPLIT / (name + ".json")
        assert digest(path) == summary["sha256"][path.as_posix()] == digest(Path("runs/split-recheck") / path.name)
        rows = load(path)
        assert Counter(r["topic"] for r in rows) == summary["by_topic"][name]
        parts.append(rows)
    all_rows = parts[0] + parts[1]
    for key in ("group", "doc", "row", "rgb", "image_filename"):
        assert len({r[key] for r in all_rows}) == 112
    assert len({normalized(r["query"]) for r in all_rows}) == 112
    assert len(parts[0]) == 84 and len(parts[1]) == 28
    return source, sorted(parts[0], key=lambda r: r["row"]), parts[1]


def images(source, rows):
    wanted = {r["row"]: r for r in rows}
    fields = ["query", "image_filename", "image", "source"]
    for rid, record in enumerate(read_rows(source, fields)):
        if rid in wanted:
            row = wanted.pop(rid)
            assert record["source"] == "pdf" and record["query"] == row["query"]
            assert record["image_filename"] == row["image_filename"]
            payload = record["image"]["bytes"]
            assert pixels(payload)["rgb"] == row["rgb"]
            with Image.open(io.BytesIO(payload)) as im:
                yield im.convert("RGB")
    assert not wanted


@torch.inference_mode()
def run(out, protocol_hash):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load("configs/verification.json")
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPali, ColPaliProcessor
    import transformers

    source, rows, _ = manifests()
    data = list(images(source, rows))
    assert len(data) == 84
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    recipe = load(cfg["model_initialization_from"])
    init = recipe["initialization"]
    commit = subprocess.check_output(["git", "-C", cfg["upstream"], "rev-parse", "HEAD"], text=True).strip()
    prior = load("runs/query-calibration/encoding.json")
    snapshots = check_model_snapshots(Path.cwd(), init)
    assert commit == recipe["source_commit"] == prior["upstream"] and snapshots == prior["snapshots"]
    torch.cuda.reset_peak_memory_stats()
    start = sync_clock()
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"], local_files_only=True, torch_dtype=torch.bfloat16,
                                    attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"])
    model.requires_grad_(False).to("cuda").eval()
    loaded = sync_clock()
    cache = np.empty((len(data), 1024, 128), np.float32)
    for i in range(0, len(data), 2):
        batch = processor.process_images(data[i:i+2]).to("cuda")
        assert tuple(batch.pixel_values.shape[-2:]) == (448, 448)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = model(**batch)
        x = page_tokens(features, batch.input_ids, batch.attention_mask, model.config.image_token_index)
        check_vectors(x)
        cache[i:i+2] = x.cpu().numpy()
    pages_end = sync_clock()
    queries = {}
    for row in rows:
        batch = processor.process_queries([row["query"]], max_length=50).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = model(**batch)
        q = query_tokens(features[0], batch.attention_mask[0])
        check_vectors(q)
        queries[str(row["row"])] = q.cpu().numpy()
    end = sync_clock()
    save(out/"ids.json", [r["row"] for r in rows])
    np.save(out/"pages.npy", cache, allow_pickle=False)
    np.savez(out/"queries.npz", **queries)
    report = dict(command=sys.argv, protocol_sha256=protocol_hash, upstream=commit, snapshots=snapshots,
                  source=digest(Path(__file__)), manifest=digest(SPLIT/"development.json"),
                  sha256={p.name:digest(p) for p in out.iterdir()}, load_seconds=loaded-start,
                  pages_seconds=pages_end-loaded, query_seconds=end-pages_end, pairs=len(queries),
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__)
    save(out/"encoding.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("protocol_hash")
    args = parser.parse_args()
    run(args.output, args.protocol_hash)
