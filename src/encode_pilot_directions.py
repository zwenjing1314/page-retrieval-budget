"""Freeze a page-only Ward choice before encoding any questions from the pilot."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from .build_merge_blocks import setup
from .build_shared_candidates import CONFIG, CAL, page_record, pack, questions, record
from .compression.merge_blocks import partition
from .compression.ward_edits import unit, cluster_means
from .encode_economics import check_vectors, save, sync_clock
from .evaluate import build
from .models import check_model_snapshots, page_tokens, query_tokens
from .score_shared_candidates import check, scan
from .utils.files import load, digest

PILOT = Path("configs/pilot_direction.json")
INTAKE = Path("runs/mmdocir-image-intake")


def place(model):
    # Keep the tied vocabulary on the CPU. Retrieval uses hidden states, not the LM logits.
    embed = model.get_input_embeddings()
    lm = model.model.language_model
    assert embed.weight.data_ptr()==lm.lm_head.weight.data_ptr()
    head = lm.lm_head
    model.set_input_embeddings(torch.nn.Identity())
    lm.lm_head = torch.nn.Identity()
    model.to("cuda")
    model.set_input_embeddings(embed)
    lm.lm_head = head
    for mod in (embed,head):
        mod.register_forward_pre_hook(lambda m,args: (args[0].cpu(),))
        mod.register_forward_hook(lambda m,args,out: out.to("cuda"))
    return model


def freeze(out,ids,features):
    cfg = load(CONFIG)
    study = load(PILOT)
    assert cfg["angles"]==[study["angle"],study["secondary_angle"]]
    ref = questions(CAL/"calibration.npz")
    assert len(ref)==study["reference_queries"]
    tokens,weights = pack(ref)
    def pool(x):
        labels,_ = partition(unit(x).cpu().double().numpy(),128)
        return cluster_means(unit(x),labels,128)
    ward,stats = build(out/"ward128", features, ids,128,pool)
    variants = {"ward128":stats}
    rows = []
    for i,page in enumerate(features):
        r = page_record(page,ward[i],cfg,i,tokens,weights,np.zeros(5))
        assert r["eligible"]>=cfg["min_clusters"]
        rows.append(r)
    menus = {}
    for ai in range(2):
        replacements = [ward.clone(),ward.clone()]
        header = []
        for i,r in enumerate(rows):
            policy = study["policy"]
            best = r["choices"][f"{policy}_{ai}"]-1
            candidates = r["menus"][ai][policy]-1
            assert best in candidates and best>=0
            slot = int(r["slots"][best])
            selected = candidates[r["slots"][candidates]==slot]
            assert len(selected)==2
            for j,k in enumerate(selected):
                replacements[j][i,slot] = torch.from_numpy(r["vectors"][ai,k]).cuda().float()
            header.append(dict(slot=slot,members=r["members"][selected].tolist(),
                          importance=r["importance"][ai,selected].tolist(),
                          fixed=int(np.where(selected==best)[0].item()),eligible=r["eligible"]))
        menus[str(ai)] = header
        for label,data in zip(("farthest","diverse"),replacements):
            name = f"{label}_{ai}"
            actual,report = build(out/name,data,ids,128,lambda x:x)
            assert torch.equal(actual,data) and report["index_bytes"]==stats["index_bytes"]
            variants[name] = report
    save(out/"choices.json",menus)
    save(out/"variants.json",variants)
    files = [out/"lock.json",out/"choices.json",out/"variants.json",out/"pages.npy"]
    files += [out/name/f for name in variants for f in ("ids.json","pages.fp16","layout.json")]
    save(out/"sealed.json",{str(f):digest(f) for f in files})


@torch.inference_mode()
def run(out):
    os.environ["HF_HUB_OFFLINE"] = "1"
    setup()
    cfg = load("configs/verification.json")
    sys.path.insert(0,str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPali,ColPaliProcessor
    import transformers
    out.mkdir(parents=True,exist_ok=False)
    recipe = load(cfg["model_initialization_from"])
    init = recipe["initialization"]
    prior = load(CAL/"encoding.json")
    commit = subprocess.check_output(["git","-C",cfg["upstream"],"rev-parse","HEAD"],text=True).strip()
    assert commit==recipe["source_commit"]==prior["upstream"]
    assert check_model_snapshots(Path.cwd(),init)==prior["snapshots"]
    assert digest(CAL/"calibration.npz")==prior["sha256"]
    folder = INTAKE/"blind"
    intake = load(INTAKE/"summary.json")
    paths = sorted(folder.glob("page_*.*"))
    ids = [p.stem for p in paths]
    assert len(set(ids))==len(ids)==intake["pilot_decoded"]
    assert all(digest(p)==intake["pilot_hashes"][p.name] for p in paths)
    cal = Path("runs/balanced-split/calibration.json")
    assert digest(cal)==prior["manifest"]
    record(out/"lock.json",paths+[Path(__file__),PILOT,CONFIG,cal,CAL/"encoding.json",CAL/"calibration.npz",
        Path("src/build_shared_candidates.py"),Path("src/evaluate.py"),Path("src/models/colpali.py"),
        Path("src/scoring/maxsim.py"),Path("src/compression/merge_blocks.py"),Path("src/compression/ward_edits.py")])
    torch.cuda.reset_peak_memory_stats()
    start = sync_clock()
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"],local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"],local_files_only=True,torch_dtype=torch.bfloat16,
                                    attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"])
    model = place(model.requires_grad_(False).eval())
    print("Model ready",flush=True)
    def encode_query(q):
        batch = processor.process_queries([q],max_length=50).to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            x = model(**batch,logits_to_keep=1)
        vec = query_tokens(x[0],batch.attention_mask[0])
        check_vectors(vec)
        return vec
    with np.load(CAL/"calibration.npz") as z:
        for r in load(cal):
            np.testing.assert_array_equal(encode_query(r["query"]).cpu().numpy(),z[r["group"]])
    print("28 calibration questions reproduced",flush=True)
    pages = []
    for p in paths:
        with Image.open(p) as im:
            batch = processor.process_images([im.convert("RGB")]).to("cuda")
        assert tuple(batch.pixel_values.shape[-2:])==(448,448)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw = model(**batch,logits_to_keep=1)
        x = page_tokens(raw,batch.input_ids,batch.attention_mask,model.config.image_token_index)
        check_vectors(x)
        pages.append(x[0])
    features = torch.stack(pages)
    np.save(out/"pages.npy",features.cpu().numpy(),allow_pickle=False)
    freeze(out,ids,features)
    print("Sealed",len(pages),"pages",flush=True)
    check(load(out/"sealed.json"))
    form = folder/"forms.json"
    assert digest(form)==intake["pilot_hashes"][form.name]
    queries = {r["card"]:encode_query(r["question"]) for r in load(form)}
    assert len(queries)==intake["pilot_relations"]
    np.savez(out/"queries.npz",**{k:v.cpu().numpy() for k,v in queries.items()})
    del model
    scores = dict(cards=list(queries),ids=ids,lengths=[len(t) for t in queries.values()])
    for name in load(out/"variants.json"):
        data = np.fromfile(out/name/"pages.fp16",np.float16).reshape(len(ids),128,128)
        scores[name] = scan(list(queries.values()),torch.from_numpy(data).cuda().float())
    np.savez(out/"scores.npz",**scores)
    summary = dict(upstream=commit,snapshots=prior["snapshots"],transformers=transformers.__version__,
                 pages=len(ids),queries=len(queries),peak_allocated=torch.cuda.max_memory_allocated(),
                 seconds=sync_clock()-start,calibration_exact=len(load(cal)),
                 hashes={str(f):digest(f) for f in [out/"sealed.json",form,out/"queries.npz",out/"scores.npz"]})
    save(out/"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
