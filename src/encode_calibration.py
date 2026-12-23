"""Encode only the fixed training-source calibration questions, offline."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import torch

from .encode_economics import check_vectors, save, sync_clock
from .models import check_model_snapshots, query_tokens
from .utils.files import digest, load


def normalized(text):
    return "".join(s for s in unicodedata.normalize("NFKC", text).casefold() if s.isalnum())


@torch.inference_mode()
def encode(out):
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load("configs/verification.json")
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPali, ColPaliProcessor
    import transformers

    manifest = Path("runs/balanced-split/calibration.json")
    assert digest(manifest) == digest(Path("runs/split-recheck/calibration.json"))
    rows = load(manifest)
    topics = Counter(r["topic"] for r in rows)
    assert list(topics.values()) == [7]*4 and len({r["group"] for r in rows}) == 28
    questions = {normalized(r["query"]) for r in rows}
    source, = (Path(cfg["economics"]) / "queries").glob("*.parquet")
    existing = {normalized(q) for q in pq.read_table(source, columns=["query"])["query"].to_pylist()}
    assert len(questions) == 28 and not existing.intersection(questions)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    recipe = load(cfg["model_initialization_from"])
    init = recipe["initialization"]
    commit = subprocess.check_output(["git", "-C", cfg["upstream"], "rev-parse", "HEAD"], text=True).strip()
    ref = load("runs/economics-embeddings/encoding.json")
    assert commit == recipe["source_commit"] == ref["upstream"]
    snapshots = check_model_snapshots(Path.cwd(), init)
    assert all(ref["snapshots"][k] == v for k, v in snapshots.items())
    torch.cuda.reset_peak_memory_stats()
    start = sync_clock()
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"], local_files_only=True,
                                    torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"])
    model.requires_grad_(False).to("cuda").eval()
    loaded = sync_clock()
    queries = {}
    for row in rows:
        batch = processor.process_queries([row["query"]], max_length=50).to("cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = model(**batch)
        vectors = query_tokens(features[0], batch.attention_mask[0])
        check_vectors(vectors)
        queries[row["group"]] = vectors.cpu().numpy()
    elapsed = sync_clock() - loaded
    path = out / "calibration.npz"
    np.savez(path, **queries)
    report = dict(command=sys.argv, upstream=commit, snapshots=snapshots, queries=len(rows), topics=topics,
                  tokens=sum(map(len, queries.values())), normalized_exact_matches=0, source=digest(Path(__file__)),
                  manifest=digest(manifest), sha256=digest(path), load_seconds=loaded-start, encode_seconds=elapsed,
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=transformers.__version__)
    save(out / "encoding.json", report)
    print(report)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    encode(parser.parse_args().output)
