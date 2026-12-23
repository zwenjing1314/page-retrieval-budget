"""Stream a local collection into a frozen feature cache without loading qrels."""
import argparse
import io
from itertools import islice
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from .audit_collections import HR, SHIFT, files
from .dataset.fingerprints import read_rows
from .encode_economics import check_vectors, save, sync_clock
from .models import check_model_snapshots, page_tokens, query_tokens
from .utils.files import digest, load


def inputs(name):
    parts, revisions = files()
    profile = load("runs/source-competition/audit.json")
    assert revisions == profile["revisions"]
    if name == "shift":
        path = parts[SHIFT]["data"]
        questions = {str(i):r["query"] for i,r in enumerate(read_rows(path,["query"]))
                     if (r["query"] or "").strip()}
        assert len(questions)==100
        images = ((i,r["image"]["bytes"]) for i,r in enumerate(read_rows(path,["image"])))
        return list(range(1000)), questions, images, revisions[SHIFT]
    if name != "hr":
        raise ValueError(name)
    manifest = Path("runs/source-competition/ids.json")
    assert digest(manifest)==profile["hr"]["ids_sha256"]
    ids = load(manifest)
    questions = {r["query_id"]:r["query"] for r in
                 read_rows(parts[HR]["queries"],["query_id","query","language"]) if r["language"]=="english"}
    assert sorted(questions)==ids["queries"]
    data = {r["corpus_id"]:r["image"]["bytes"] for r in read_rows(parts[HR]["corpus"],["corpus_id","image"])}
    assert sorted(data)==ids["pages"]
    return ids["pages"], {str(q):questions[q] for q in sorted(questions)}, iter(sorted(data.items())), revisions[HR]


@torch.inference_mode()
def run(out, name, protocol_hash):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load("configs/verification.json")
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPali, ColPaliProcessor
    import transformers

    ids, questions, images, revision = inputs(name)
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
    cache = np.empty((len(ids),1024,128),np.float32)
    for i in range(0,len(ids),2):
        pairs = list(islice(images,2))
        assert [p for p,_ in pairs]==ids[i:i+2]
        data = [Image.open(io.BytesIO(b)).convert("RGB") for _,b in pairs]
        batch = processor.process_images(data).to("cuda")
        assert tuple(batch.pixel_values.shape[-2:]) == (448,448)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            features = model(**batch)
        x = page_tokens(features,batch.input_ids,batch.attention_mask,model.config.image_token_index)
        check_vectors(x)
        cache[i:i+len(data)] = x.cpu().numpy()
        if (i+len(data))%100==0:
            print(i+len(data),flush=True)
    assert next(images,None) is None
    pages_end = sync_clock()
    encoded = {}
    for qid, text in questions.items():
        batch = processor.process_queries([text],max_length=50).to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            features = model(**batch)
        q = query_tokens(features[0],batch.attention_mask[0])
        check_vectors(q)
        encoded[qid] = q.cpu().numpy()
    end = sync_clock()
    save(out/"ids.json",ids)
    np.save(out/"pages.npy",cache,allow_pickle=False)
    np.savez(out/"queries.npz",**encoded)
    report = dict(command=sys.argv, protocol_sha256=protocol_hash, upstream=commit, snapshots=snapshots,
                  collection=name, revision=revision, source=digest(Path(__file__)),
                  sha256={p.name:digest(p) for p in out.iterdir()}, load_seconds=loaded-start,
                  pages_seconds=pages_end-loaded, query_seconds=end-pages_end, queries=len(encoded), pages=len(ids),
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__)
    save(out/"encoding.json",report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("collection",choices=["shift","hr"])
    parser.add_argument("protocol_hash")
    args = parser.parse_args()
    run(args.output,args.collection,args.protocol_hash)
