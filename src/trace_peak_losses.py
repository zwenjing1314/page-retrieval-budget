"""Describe peak changes on previously identified top-five boundary pairs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from .analyze_capacity import recover_labels
from .encode_economics import save
from .utils.files import load, digest


def trace(page, representatives, labels, q):
    full = q @ page.T
    peaks = q @ representatives.T
    best, idx = full.max(1)
    compressed, _ = peaks.max(1)
    own = peaks[torch.arange(len(q), device=q.device), labels[idx]]
    return dict(own_loss=best-own, compensated=compressed-own, net_loss=best-compressed,
                tied=(full == best[:, None]).sum(1) > 1)


@torch.inference_mode()
def run(out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    out.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    folder = Path("runs/economics-fixed-128")
    cache = Path("runs/economics-embeddings")
    ids = load(cache / "ids.json")
    sources = [Path(__file__), Path("src/analyze_capacity.py")]
    for n, h in load(cache / "encoding.json")["sha256"].items():
        assert digest(cache/n) == h
    raw = torch.from_numpy(np.load(cache / "pages.npy")).cuda()
    with np.load(cache / "queries.npz") as qs:
        queries = {key:torch.from_numpy(qs[key]).cuda() for key in qs.files}
    matrices = []
    for key in ("full", "ward128"):
        file = folder/key/"pages.fp16"
        assert digest(file) == load(folder/"summary.json")["methods"][key]["vectors_sha256"]
        matrices.append(torch.from_numpy(np.fromfile(file, np.float16).reshape(len(ids), -1, 128)).cuda().float())
    labels = {}
    stats = {}
    for cohort in ["lost", "gained"]:
        pairs = Path(f"runs/ward-edits-verified/128-ward-{cohort}.json")
        sources.append(pairs)
        rows = []
        for r in load(pairs):
            q = queries[r["query"]]
            traces = []
            for page in [r["positive"], r["competitor"]]:
                i = ids.index(page)
                if i not in labels:
                    lab = recover_labels(raw[i], matrices[1][i])
                    labels[i] = torch.as_tensor(lab, device="cuda")
                traces.append(trace(matrices[0][i], matrices[1][i], labels[i], q))
            gap = {key:(traces[0][key]-traces[1][key]).double() for key in ("own_loss","compensated","net_loss")}
            assert torch.allclose(gap["own_loss"]-gap["compensated"], gap["net_loss"], atol=1e-6)
            net = gap["net_loss"].sum().item()
            assert abs(abs(net)-r["error"]) < 2e-5, (cohort, r, net)
            j = int((gap["net_loss"] if cohort=="lost" else -gap["net_loss"]).argmax())
            focal = traces[0 if cohort=="lost" else 1]
            rows.append(dict(r, token=j, focal_switched=bool(focal["compensated"][j] > 0),
                             focal_tied=bool(focal["tied"][j]), **{k:v.sum().item() for k,v in gap.items()}))
        save(out / f"{cohort}.json", rows)
        stats[cohort] = dict(pairs=len(rows), switched=sum(r["focal_switched"] for r in rows),
                             tied=sum(r["focal_tied"] for r in rows),
                             means={k:sum(r[k] for r in rows)/len(rows)
                                    for k in ("own_loss","compensated","net_loss")})
    print(stats)
    save(out/"summary.json", dict(stats=stats, command=sys.argv, sha256={str(p):digest(p) for p in sources}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
