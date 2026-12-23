"""Build and replay query-weighted and uniform transport controls on Economics."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from .compression.transport import TransportPool, prior_tokens
from .dataset.economics import read_manifest
from .diagnose_edits import CAL, CACHE, ROOT, questions
from .encode_economics import save, sync_clock
from .evaluate import build, retrieve
from .evaluation.ranking import binary_metrics, by_intent, paired
from .utils.files import check_snapshot, digest, load
from .verify_baselines import recompute
import pyarrow.parquet as pq


@torch.inference_mode()
def main(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(exist_ok=False, parents=True)
    torch.cuda.reset_peak_memory_stats()
    config = load("configs/verification.json")
    protocol_path = ROOT/"reference-audit/protocol.json"
    assert digest(protocol_path) == load(ROOT/"reference-audit/audit.json")["protocol_sha256"]
    protocol = load(protocol_path)
    prior_meta = load(CAL/"encoding.json")
    raw_meta = load(CACHE/"encoding.json")
    assert all(digest(CACHE/n) == v for n, v in raw_meta["sha256"].items())
    assert digest(CAL/"calibration.npz") == prior_meta["sha256"]
    assert all(raw_meta["snapshots"][n] == v for n, v in prior_meta["snapshots"].items())
    manifest = ROOT/"balanced-split/calibration.json"
    assert digest(manifest) == prior_meta["manifest"]
    reference = ROOT/"economics-fixed-128"
    assert load(reference/"settings.json")["encoding"] == raw_meta
    ref = load(reference/"summary.json")["methods"]["ward128"]
    ids = load(CACHE/"ids.json")
    raw = torch.from_numpy(np.load(CACHE/"pages.npy")).cuda()
    assert raw.shape == (452,1024,128) and raw.dtype == torch.float32
    start = sync_clock()
    calibration = questions(CAL/"calibration.npz")
    rows = load(manifest)
    assert [r["group"] for r in rows] == list(calibration)
    topics = Counter(r["topic"] for r in rows)
    assert list(topics.values()) == [7]*4
    groups = {t:torch.cat([calibration[r["group"]] for r in rows if r["topic"] == t]) for t in topics}
    prior = prior_tokens(list(groups.values()))
    assert prior.shape == (793,128)
    elapsed = sync_clock()-start
    src = [Path(__file__), Path("src/compression/transport.py"), Path("src/evaluate.py"),
           manifest, CACHE/"encoding.json", CAL/"encoding.json", protocol_path]
    params = dict(eps=.05, temperature=.05, damping=.982, inner=5, outer=5, count=128)
    save(out/"settings.json", dict(command=sys.argv, source={str(p):digest(p) for p in src},
         parameters=params, topic_counts={k:len(v) for k,v in groups.items()}, prior_seconds=elapsed,
         torch=torch.__version__, gpu=torch.cuda.get_device_name(), config=config))
    indexes = {}
    for name, signal in [("demand_transport",prior), ("uniform_transport",None)]:
        pool = TransportPool(prior=signal, **params)
        matrix, info = build(out/name, raw, ids, 128, pool)
        assert info["files"] == ref["files"]
        save(out/f"{name}-transport.json", pool.stats)
        info["empty_total"] = sum(r["empty"] for r in pool.stats)
        info["empty_pages"] = sum(r["empty"] > 0 for r in pool.stats)
        info["mean_target_relative_error"] = np.mean([r["target_mean_rel"] for r in pool.stats]).item()
        info["max_source_absolute_error"] = max(r["source_max_abs"] for r in pool.stats)
        for page, stored in zip(raw, matrix):
            if not torch.equal(pool(page).half().float(), stored):
                raise ValueError("Reconstruction mismatch")
        info["verified_pages"] = len(raw)
        indexes[name] = (matrix,info)
        print(name, info, flush=True)
    data = Path(config["economics"])
    assert check_snapshot(data) == raw_meta["snapshots"]["economics"]
    _, ordered, languages, intents, _ = read_manifest(dict(load(config["reference_inputs"]),economics=data))
    assert ordered == ids
    labels = {}
    path, = (data/"qrels").glob("*.parquet")
    for row in pq.read_table(path,columns=["query-id","corpus-id","score"]).to_pylist():
        assert row["score"] == 2
        labels.setdefault(str(row["query-id"]),set()).add(row["corpus-id"])
    queries = questions(CACHE/"queries.npz")
    assert languages.keys() == queries.keys()
    ward = load(reference/"ward128-metrics.json")
    scores = {"ward":[r["nDCG@5"] for r in ward["per_intent"]]}
    methods = {}
    for name,(matrix,info) in indexes.items():
        rows,times = retrieve(matrix,np.array(ids),queries,protocol["retrieval"],protocol["timing"])
        for q,r in rows.items():
            m = binary_metrics(r["top100"],labels[q])
            independent = recompute(r["top100"],labels[q])
            assert all(abs(m[k]-independent[k])<1e-12 for k in m)
            r["metrics"] = m
        values,means = by_intent(rows,intents)
        ranking = out/f"{name}-rankings.json"
        save(ranking,rows)
        info.update(mean=means,rankings_sha256=digest(ranking),scan_seconds=times,
                    qps=len(rows)/float(np.median(times)))
        save(out/f"{name}-metrics.json",dict(info,per_intent=values))
        methods[name]=info
        scores[name]=[r["nDCG@5"] for r in values]
    contrasts = {f"{a}_minus_{b}":paired(scores[a],scores[b],protocol["paired_bootstrap"])
                 for a,b in (("demand_transport","ward"),("uniform_transport","ward"),
                             ("demand_transport","uniform_transport"))}
    save(out/"summary.json",dict(methods=methods,paired=contrasts,peak_bytes=torch.cuda.max_memory_allocated()))
    print(contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
