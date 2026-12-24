"""Index all available pages of the sampled documents without reading pilot question text."""
import argparse
import io
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .build_merge_blocks import setup
from .build_shared_candidates import CAL, CONFIG, pack, page_record, questions, record
from .compression.merge_blocks import partition
from .compression.ward_edits import cluster_means, unit
from .encode_economics import check_vectors, save, sync_clock
from .encode_pilot_directions import place
from .evaluate import build
from .models import check_model_snapshots, page_tokens
from .score_shared_candidates import check
from .utils.files import digest, load


def select_pages(pages, keys):
    docs = {row["doc"] for row in keys.values()}
    assert len(keys) == len(docs)
    indices = [i for i, page in enumerate(pages) if page["doc"] in docs]
    lookup = {(pages[i]["doc"], pages[i]["page"]): i for i in indices}
    assert len(lookup) == len(indices)
    targets = {alias: lookup[r["doc"], int(r["page"])] for alias, r in keys.items()}
    return indices, targets


def encode(path, pages, indices, init):
    from colpali_engine.models import ColPali, ColPaliProcessor

    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"], local_files_only=True, torch_dtype=torch.bfloat16,
                                   attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"])
    model = place(model.requires_grad_(False).eval())
    images = pq.ParquetFile(path, memory_map=True, pre_buffer=False)
    subset = set(indices)
    vectors = []
    offset = 0
    for batch in images.iter_batches(batch_size=32, columns=["image"], use_threads=False):
        for i in range(offset, offset + len(batch)):
            if i not in subset:
                continue
            assert indices[len(vectors)] == i
            payload = batch.column(0)[i-offset].as_py()
            assert sha256(payload).hexdigest() == pages[i]["image"]
            with Image.open(io.BytesIO(payload)) as im:
                tokens = processor.process_images([im.convert("RGB")]).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**tokens, logits_to_keep=1)
            x = page_tokens(output, tokens.input_ids, tokens.attention_mask, model.config.image_token_index)[0]
            check_vectors(x)
            vectors.append(x)
            if len(vectors) % 50 == 0:
                print("Encoded", len(vectors), flush=True)
        offset += len(batch)
    assert offset == len(pages) and len(vectors) == len(indices)
    return torch.stack(vectors)


def ward_pool(x):
    normalized = unit(x)
    labels, _ = partition(normalized.cpu().double().numpy(), 128)
    return cluster_means(normalized, labels, 128)


@torch.inference_mode()
def run(out):
    setup()
    os.environ["HF_HUB_OFFLINE"] = "1"
    seed = Path("runs/pilot-directions")
    pixels = Path("runs/pilot-pixels")
    manifests = [seed/"lock.json", seed/"sealed.json", pixels/"summary.json", Path("runs/roles-pilot/manifest.json")]
    for file in manifests:
        data = load(file)
        check(data.get("hashes", data))
    path = Path("data/raw/MMDocIR/MMDocIR_Train_Dataset/parquet/MP-DocVQA_filter.parquet")
    assert digest(path) == load(pixels/"summary.json")["parquet_sha256"]
    keys = Path("runs/roles-pilot/private/key.json")
    pages = load(pixels/"pages.json")
    indices, targets = select_pages(pages, load(keys))
    ids = [f"{i:06d}" for i in indices]
    assert len(indices) == 377 and sorted(targets) == load(seed/"ward128/ids.json")
    cfg = load("configs/verification.json")
    recipe = load(cfg["model_initialization_from"])
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    commit = subprocess.check_output(["git", "-C", cfg["upstream"], "rev-parse", "HEAD"], text=True).strip()
    assert commit == recipe["source_commit"]
    init = recipe["initialization"]
    snapshots = check_model_snapshots(Path.cwd(), init)
    assert snapshots == load(CAL/"encoding.json")["snapshots"]
    out.mkdir(exist_ok=False, parents=True)
    record(out/"lock.json", manifests + [keys, Path(__file__), pixels/"pages.json", Path("src/encode_pilot_directions.py"),
                                         Path(cfg["model_initialization_from"]), Path("configs/verification.json")])
    start = sync_clock()
    features = encode(path, pages, indices, init)
    rows = [indices.index(targets[k]) for k in sorted(targets)]
    np.testing.assert_array_equal(features[rows].cpu().numpy(), np.load(seed/"pages.npy"))
    np.save(out/"features.npy", features.cpu().numpy(), allow_pickle=False)
    print("Reproduced all sampled images", flush=True)
    methods = {}
    full, methods["full"] = build(out/"full", features, ids, 1024, lambda x: x)
    del full
    ward, methods["ward128"] = build(out/"ward128", features, ids, 128, ward_pool)
    expected = np.fromfile(seed/"ward128/pages.fp16", np.float16).reshape(len(rows), 128, 128)
    np.testing.assert_array_equal(ward[rows].cpu().numpy(), expected)
    config = load(CONFIG)
    study = load("configs/pilot_direction.json")
    tokens, weights = pack(questions(CAL/"calibration.npz"))
    actions = np.zeros((len(config["angles"]), len(ids)), int)
    updated = [ward.clone() for _ in config["angles"]]
    times = np.zeros(5)
    for i, page in enumerate(features):
        r = page_record(page, ward[i], config, i, tokens, weights, times)
        for ai in range(len(updated)):
            pick = r["choices"][f'{study["policy"]}_{ai}']
            if not pick:
                continue
            slot = r["slots"][pick-1]
            updated[ai][i, slot] = torch.from_numpy(r["vectors"][ai, pick-1]).cuda().float()
            actions[ai, i] = int(r["members"][pick-1]) + 1
    ref = load(seed/"choices.json")
    for ai, replacement in enumerate(updated):
        name = f"span_{ai}"
        index, methods[name] = build(out/name, replacement, ids, 128, lambda x: x)
        assert torch.equal(index, replacement)
        assert methods[name]["index_bytes"] == methods["ward128"]["index_bytes"]
        expected = [x["members"][x["fixed"]] + 1 for x in ref[str(ai)]]
        np.testing.assert_array_equal(actions[ai, rows], expected)
        assert torch.equal((index != ward).any(-1).sum(-1).cpu(), torch.from_numpy((actions[ai] > 0).astype(int)))
    save(out/"actions.json", actions.tolist())
    files = [out/"lock.json", out/"features.npy", out/"actions.json"]
    files += [out/name/f for name in methods for f in ("pages.fp16", "layout.json", "ids.json")]
    stats = dict(methods=methods, angles=config["angles"], edited=(actions > 0).sum(1).tolist(), targets=targets,
                 snapshots=snapshots, upstream=commit, seconds=sync_clock()-start, peak=torch.cuda.max_memory_allocated(),
                 hashes={str(f): digest(f) for f in files})
    save(out/"summary.json", stats)
    print("Indexed", len(indices), stats["edited"], stats["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
