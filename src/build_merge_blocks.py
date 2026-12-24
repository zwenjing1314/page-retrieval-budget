"""Construct page-only alternatives and calibration-only choices before evaluation."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from .compression.merge_blocks import build, materialize, best_states
from .diagnose_edits import CACHE, CAL, ROOT, read_index, questions, pack
from .encode_economics import save
from .utils.files import load, digest

CONFIG = Path("configs/merge_mechanism.json")
FIXED = ROOT / "economics-fixed-128"


def setup():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False


def peaks(sim, slots, extra):
    """Return [states,tokens] by branching on each disjoint pair of slots."""
    mask = torch.ones(sim.shape[1], device=sim.device, dtype=torch.bool)
    mask[slots] = False
    h = sim[:, mask].amax(1)[None, :]
    before = sim[:, slots].reshape(len(sim), -1, 2).amax(2).T
    after = extra.reshape(len(sim), -1, 2).amax(2).T
    for a, b in zip(before, after):
        h = torch.cat([torch.maximum(h, a), torch.maximum(h, b)])
    return h


def write_index(path, vectors):
    path.mkdir()
    origin = FIXED / "ward128"
    assert vectors.shape == (452, 128, 128) and vectors.dtype == np.float16
    vectors.tofile(path / "pages.fp16")
    for file in ["ids.json", "layout.json"]:
        shutil.copyfile(origin / file, path / file)
    size = sum(p.stat().st_size for p in path.iterdir())
    assert size == load(FIXED / "summary.json")["methods"]["ward128"]["index_bytes"]
    assert np.array_equal(np.fromfile(path / "pages.fp16", np.float16), vectors.ravel())
    return dict(bytes=size, sha256=digest(path / "pages.fp16"))


@torch.inference_mode()
def run(out):
    setup()
    out.mkdir(parents=True, exist_ok=False)
    cfg = load(CONFIG)
    files = [CONFIG, Path(__file__), Path("src/compression/merge_blocks.py"),
             Path("src/compression/ward_edits.py"), CACHE/"encoding.json",
             FIXED/"summary.json", CAL/"encoding.json"]
    hashes = {str(p):digest(p) for p in files}
    assert all(digest(CACHE/n) == h for n,h in load(CACHE/"encoding.json")["sha256"].items())
    assert digest(CAL/"calibration.npz") == load(CAL/"encoding.json")["sha256"]
    ids = load(CACHE/"ids.json")
    src = torch.from_numpy(np.load(CACHE/"pages.npy")).cuda()
    ward = read_index(FIXED, "ward128", ids, 128, load(FIXED/"summary.json")["methods"]["ward128"])
    base = ward.half().cpu().numpy()
    rng = np.random.default_rng(cfg["seed"])
    calib = questions(CAL/"calibration.npz")
    tokens, weights = pack(calib)
    assert len(calib) == 28 and len(tokens) == 793
    data = {p:[] for p in cfg["profiles"]}
    original = []
    for page, (raw, ref) in enumerate(zip(src, ward)):
        labels, options = build(raw, ref, cfg, rng)
        original.append(labels)
        dots = tokens @ ref.T
        for name, (blocks, changed, extra) in options.items():
            slots = np.array([b[:2] for b in blocks]).ravel()
            h = peaks(dots, slots, tokens @ torch.from_numpy(extra).cuda().float().T)
            utility = (h.double()*weights).sum(1).cpu().numpy()
            data[name].append((slots, changed, extra, blocks, best_states(utility)))
        if (page+1) % 100 == 0:
            print("Rebuilt",page+1,flush=True)
    np.save(out/"original.npy", np.array(original))
    stats = {}
    for name, values in data.items():
        folder = out/name
        folder.mkdir()
        slots, changed, extra, blocks, chosen = [np.array(v) for v in zip(*values)]
        np.savez(folder/"choices.npz", slots=slots, changed=changed, extra=extra, blocks=blocks,
                 calibration=chosen, random=rng.integers(1 << cfg["blocks"], size=len(ids)))
        methods = {"calibration":chosen}
        if name == cfg["profiles"][0]:
            for label, choice in zip(["original", "first", "second", "both"],range(4)):
                methods[label] = np.full(len(ids),choice)
        result = {}
        for key, masks in methods.items():
            vectors = materialize(base, slots, extra, masks)
            result[key] = write_index(folder/key, vectors)
            if key == "original":
                assert result[key]["sha256"] == digest(FIXED/"ward128/pages.fp16")
        stats[name] = dict(indices=result, choices_sha256=digest(folder/"choices.npz"))
    save(out/"built.json", dict(inputs=hashes, config=cfg, profiles=stats, pages=len(ids),
                               assignment_sha256=digest(out/"original.npy")))
    print("Completed", len(ids), list(stats),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
