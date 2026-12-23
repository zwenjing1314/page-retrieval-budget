"""Replay stored offsets, verify pair counts and check sensitivity by intent."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .dataset.economics import read_manifest
from .diagnose_edits import ROOT, CACHE, CAL, questions, read_index
from .encode_economics import save
from .utils.files import digest, load
from .verify_baselines import recompute


def score_matrix(pages, queries):
    # Retain the production FP32 reduction order for exact ties.
    chunks = []
    for block in pages.split(32):
        chunks.append(torch.stack([(q.float() @ block.transpose(1, 2)).max(2).values.sum(1)
                                   for q in queries.values()]))
    return torch.cat(chunks, 1).double().cpu().numpy()


def calibration_mean(pages, calibration):
    # Independent per-token average with double-precision accumulation.
    tokens = torch.cat(list(calibration.values())).float()
    result = []
    for block in pages.split(16):
        peaks = (tokens @ block.flatten(0, 1).T).reshape(len(tokens), len(block), -1).amax(2)
        result.extend(torch.stack([x.double().mean(0) for x in
                      peaks.split([len(q) for q in calibration.values()])]).mean(0).tolist())
    return np.asarray(result)


@torch.inference_mode()
def verify(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = ROOT / "economics-boundary"
    settings = load(root / "settings.json")
    for path, sha in settings["sha256"].items():
        assert digest(Path(path)) == sha
    cfg = load("configs/verification.json")
    data = Path(cfg["economics"])
    corpus, ids, languages, groups, _ = read_manifest(dict(load(cfg["reference_inputs"]), economics=data))
    labels = defaultdict(set)
    file, = (data / "qrels").glob("*.parquet")
    for r in pq.read_table(file).to_pylist():
        assert r["score"] == 2
        labels[str(r["query-id"])].add(r["corpus-id"])
    queries = questions(CACHE / "queries.npz")
    calib = questions(CAL / "calibration.npz")
    assert queries.keys() == languages.keys() and len(calib) == 28
    lengths = np.array([len(q) for q in queries.values()])[:, None]
    doc_by_id = {r["corpus-id"]: r["doc-id"] for r in corpus}
    doc = np.array([doc_by_id[i] for i in ids])

    def index(k):
        folder = ROOT / f"economics-fixed-{min(k,128)}"
        key = "full" if k == 1024 else f"ward{k}"
        return read_index(folder, key, ids, k, load(folder / "summary.json")["methods"][key])

    full = index(1024)
    target = calibration_mean(full, calib)
    scores = score_matrix(full, queries)
    ref = np.argsort(-scores, kind="stable")[:, :10]
    result = {}
    for k in (128, 64, 34):
        folder = root / str(k)
        report = load(folder / "summary.json")
        ward = index(k)
        residual = target - calibration_mean(ward, calib)
        bias = np.fromfile(folder / "offset.fp32", "<f4")
        err = float(np.max(abs(residual - residual.mean() - bias)))
        assert err < 1e-6
        base = score_matrix(ward, queries)
        outcomes = {}
        for name in ("ward", "offset", "shuffle_0", "shuffle_1", "shuffle_2"):
            rows = load(folder / (name + "-details.json"))
            stats = report["methods"][name]
            delta = np.zeros_like(bias) if name == "ward" else np.fromfile(folder / (name + ".fp32"), "<f4")
            if name.startswith("shuffle"):
                np.testing.assert_array_equal(delta, np.random.default_rng(int(name[-1])).permutation(bias))
            current = base + lengths * delta.astype(float)
            order = np.argsort(-current, kind="stable")
            ranks = np.argsort(order)
            metrics = []
            for i, q in enumerate(queries):
                row = rows[q]
                top = order[i, :100]
                actual = [ids[j] for j in top]
                assert actual == row["top100"]
                np.testing.assert_allclose(current[i, top], row["scores"], atol=1e-6, rtol=0)
                m = recompute(actual, labels[q])
                metrics.append(m)
                for field, value in m.items():
                    assert abs(value - row["metrics"][field]) < 1e-12
                a, b = ref[i, :5, None], ref[i, None, 5:]
                flipped = ranks[i, a] > ranks[i, b]
                positive = np.isin(ids, list(labels[q]))
                subset = positive[a] & ~positive[b]
                assert flipped.sum() == row["flips"] and subset.sum() == row["eligible"]
                assert (flipped & subset).sum() == row["harmful"]
                e = scores[i] - current[i]
                assert abs(abs(e[a] - e[b]).mean() - row["margin_mae"]) < 1e-10
            for field, value in stats["mean"].items():
                assert abs(np.mean([m[field] for m in metrics]) - value) < 1e-12
            outcomes[name] = {q: m["nDCG@5"] for q, m in zip(queries, metrics)}
        diff = {q: v - outcomes["ward"][q] for q, v in outcomes["offset"].items()}
        intent = np.array([np.mean([diff[str(q)] for q in g["query_ids"].values()]) for g in groups])
        loo = (intent.sum() - intent) / (len(intent) - 1)
        per_language = {lang: np.mean([diff[q] for q in diff if languages[q] == lang]).item()
                        for lang in sorted(set(languages.values()))}
        between = sum(np.sum(doc == d) * (bias[doc == d].astype(float).mean() - bias.mean())**2
                      for d in np.unique(doc))
        result[k] = dict(max_abs_bias_error=err, checked=len(outcomes)*len(queries),
                         delta_by_language=per_language, leave_one_out=[loo.min().item(), loo.max().item()],
                         document_count=len(np.unique(doc)),
                         between_document_variance_share=float(between / (len(ids)*bias.astype(float).var())))
    save(out / "audit.json", dict(results=result, verifier=digest(Path(__file__)),
         peak_bytes=torch.cuda.max_memory_allocated()))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
