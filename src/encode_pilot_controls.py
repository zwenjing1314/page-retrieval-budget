"""Frozen matched page scores and a post-hoc organization-name perturbation."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .build_merge_blocks import setup
from .build_shared_candidates import record
from .compression.merge_blocks import partition
from .compression.ward_edits import unit,cluster_means
from .encode_economics import check_vectors,save
from .encode_pilot_directions import place
from .models import check_model_snapshots,page_tokens,query_tokens
from .score_shared_candidates import check
from .utils.files import load,digest


@torch.inference_mode()
def run(out,cache):
    setup()
    os.environ["HF_HUB_OFFLINE"]="1"
    config = Path("configs/pilot_wording.json")
    study = load(config)
    pilot = Path("runs/pilot-checks")
    blind = Path("runs/mmdocir-image-intake/blind")
    records = load(pilot/"mapping.json")
    check(load(cache/"summary.json")["hashes"])
    check(load(cache/"lock.json")["hashes"])
    check(load(cache/"sealed.json"))
    controls = {r["card"]:r["question"] for r in load(blind/"forms.json") if r["image_ref"]==study["alias"]}
    assert set(controls)==set(study["pairs"])
    assert all(controls[k] in v and "FDLI" in v[0] and "FDLI" not in v[1] for k,v in study["pairs"].items())
    cfg = load("configs/verification.json")
    sys.path.insert(0,str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPali,ColPaliProcessor
    init = load(cfg["model_initialization_from"])["initialization"]
    assert check_model_snapshots(Path.cwd(),init)==load(cache/"summary.json")["snapshots"]
    out.mkdir(parents=True,exist_ok=False)
    record(out/"lock.json",[Path(__file__),config,cache/"summary.json",pilot/"mapping.json",
           Path("runs/pilot-reading/paired.json"),Path("runs/pilot-contrast/summary.json"),Path("runs/pilot-menu/summary.json")])
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"],local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"])
    model = place(model.requires_grad_(False).eval())
    def page(path):
        with Image.open(path) as im:
            batch = processor.process_images([im.convert("RGB")]).to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw = model(**batch,logits_to_keep=1)
        x = page_tokens(raw,batch.input_ids,batch.attention_mask,model.config.image_token_index)[0]
        check_vectors(x)
        return x
    original = np.load(cache/"pages.npy")
    ids = load(cache/"ward128/ids.json")
    for alias in records["eligible"]:
        x = page(blind/(alias+".png"))
        np.testing.assert_array_equal(x.cpu().numpy(),original[ids.index(alias)])
    print("Page cache reproduced",flush=True)
    alt = {}
    with np.load(cache/"queries.npz") as old:
        for k,v in study["pairs"].items():
            for col,text in zip(study["columns"],v):
                batch = processor.process_queries([text],max_length=50).to("cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    raw = model(**batch,logits_to_keep=1)
                query = query_tokens(raw[0],batch.attention_mask[0])
                check_vectors(query)
                alt[k+"_"+col] = query.cpu().numpy()
                if controls[k]==text:
                    np.testing.assert_array_equal(old[k],alt[k+"_"+col])
    np.savez(out/"wording.npz",**alt)
    print("Original questions reproduced",flush=True)
    data = {}
    for entry in records["files"]:
        file = pilot/entry["name"]
        assert digest(file)==entry["sha256"]
        x = unit(page(file))
        labels,_ = partition(x.cpu().double().numpy(),128)
        data[str(entry["idx"])] = cluster_means(x,labels,128).half().cpu().numpy()
    np.savez(out/"other_ward.npz",**data)
    save(out/"summary.json",dict(checks=dict(pages=len(records["eligible"]),questions=len(controls)),
        other_pages=len(data),peak=torch.cuda.max_memory_allocated(),
        hashes={str(p):digest(p) for p in [out/"lock.json",out/"wording.npz",out/"other_ward.npz"]}))
    print(len(data),"other pages",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("cache",type=Path)
    args=parser.parse_args()
    run(args.output,args.cache)
