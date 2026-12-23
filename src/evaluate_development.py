"""Build fixed page indexes before evaluating the paired development questions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import scipy
import torch

from .analyze_boundary import calibration_scores
from .compression import WardPool
from .compression.transport import TransportPool, prior_tokens
from .diagnose_edits import CAL, ROOT, questions
from .encode_development import SPLIT
from .encode_economics import save, sync_clock
from .evaluate import build
from .evaluation.boundary import offset
from .evaluation.ranking import binary_metrics, paired, rank
from .scoring import maxsim
from .utils.files import digest, load

CACHE = ROOT / "development-embeddings"
BUDGETS = (128, 64, 34)


def controls(full, reduced, lengths, seeds):
    residual = offset(full, reduced, lengths)
    values = dict(offset=residual, compressed=offset(np.zeros_like(reduced), reduced, lengths),
                  zero=np.zeros_like(residual))
    for seed in seeds:
        values[f"shuffle_{seed}"] = np.random.default_rng(seed).permutation(residual)
    return values


def scan(page, ids, queries, protocol, bias):
    def one_pass():
        result = {}
        for q, tokens in queries.items():
            scores = maxsim(tokens, page, protocol["retrieval"]["page_block"]).cpu().numpy().astype(float)
            if bias is not None:
                scores += len(tokens)*bias
            idx = rank(ids, scores, len(ids))
            result[q] = dict(order=ids[idx].tolist(), scores=scores[idx].tolist())
        return result

    first = one_pass()
    durations = []
    for _ in range(protocol["timing"]["measured_passes"]):
        start = sync_clock()
        rows = one_pass()
        durations.append(sync_clock()-start)
        assert first == rows
    for q, r in rows.items():
        r["position"] = r["order"].index(int(q))+1
        r["metrics"] = binary_metrics(r["order"], {int(q)})
    return rows, durations


def contrast(x, y, topics, bootstrap):
    delta = x-y
    stats = paired(x, y, bootstrap)
    stats["without_best"] = float(np.delete(delta, delta.argmax()).mean())
    stats["by_topic"] = {t:float(delta[topics == t].mean()) for t in np.unique(topics).tolist()}
    stats["entered"] = int(np.sum((x>0) & (y==0)))
    stats["exited"] = int(np.sum((x==0) & (y>0)))
    return stats


def passes(stats):
    return all(s["mean"] > 0 and s["without_best"] > 0 for s in stats)


@torch.inference_mode()
def evaluate(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    enc = load(CACHE/"encoding.json")
    assert digest(SPLIT/"development.json") == enc["manifest"]
    assert all(digest(CACHE/n) == h for n,h in enc["sha256"].items())
    ids = load(CACHE/"ids.json")
    dev = sorted(load(SPLIT/"development.json"), key=lambda r:r["row"])
    assert ids == [r["row"] for r in dev] and len(set(ids)) == 84
    topics = np.array([r["topic"] for r in dev])
    settings = ROOT/"economics-transport/settings.json"
    config = load(settings)
    assert all(digest(Path(p)) == h for p,h in config["source"].items())
    protocol = load(ROOT/"reference-audit/protocol.json")
    assert protocol["timing"]["warmup_passes"] == 1 and protocol["random_seeds"] == [0,1,2]
    cal = load(CAL/"encoding.json")
    assert digest(CAL/"calibration.npz") == cal["sha256"] and enc["snapshots"] == cal["snapshots"]
    src = [Path(__file__), settings, CACHE/"encoding.json", CAL/"encoding.json", SPLIT/"development.json",
           Path("src/evaluation/boundary.py"), Path("src/evaluation/ranking.py"), Path("src/analyze_boundary.py"),
           Path("src/diagnose_edits.py"), Path("src/scoring/maxsim.py"), Path("training/src/compression.py")]
    save(out/"settings.json", dict(command=sys.argv, protocol_sha256=enc["protocol_sha256"],
         sources={str(p):digest(p) for p in src}, torch=torch.__version__, scipy=scipy.__version__,
         numpy=np.__version__, gpu=torch.cuda.get_device_name(), bootstrap=protocol["paired_bootstrap"]))
    raw = torch.from_numpy(np.load(CACHE/"pages.npy")).cuda()
    assert raw.shape == (84,1024,128) and raw.dtype == torch.float32
    start = sync_clock()
    calib = questions(CAL/"calibration.npz")
    lengths = [len(q) for q in calib.values()]
    rows = load(SPLIT/"calibration.json")
    assert list(calib) == [r["group"] for r in rows] and len(rows) == 28
    groups = [torch.cat([calib[r["group"]] for r in rows if r["topic"] == t])
              for t in config["topic_counts"]]
    assert list(map(len,groups)) == list(config["topic_counts"].values())
    prior = prior_tokens(groups)
    prior_seconds = sync_clock()-start
    indexes, matrices, variants = {}, {}, {}
    for name, k, pool in [("full", 1024, lambda x:x),
                          ("magic", 128, TransportPool(prior=prior, **config["parameters"])),
                          *((f"ward{k}", k, WardPool(k)) for k in BUDGETS)]:
        matrix, info = build(out/name, raw, ids, k, pool)
        if name == "magic":
            save(out/"transport.json", pool.stats)
            info.update(empty=sum(r["empty"] for r in pool.stats),
                        target_rel=float(np.mean([r["target_mean_rel"] for r in pool.stats])))
        matrices[name], indexes[name] = matrix, info
        variants[name] = (name, None)
    assert indexes["magic"]["files"] == indexes["ward128"]["files"]
    start = sync_clock()
    full = calibration_scores(matrices["full"], calib)
    timings = {"full":sync_clock()-start}
    biases = {}
    for k in BUDGETS:
        base = f"ward{k}"
        start = sync_clock()
        reduced = calibration_scores(matrices[base], calib)
        timings[base] = sync_clock()-start
        start = sync_clock()
        for mode, arr in controls(full, reduced, lengths, protocol["random_seeds"]).items():
            name = f"{mode}_{k}"
            p = out/(name+".fp32")
            assert np.isfinite(arr).all() and len(arr) == len(ids)
            with p.open("xb") as stream:
                stream.write(arr.tobytes())
            assert p.stat().st_size == 4*len(ids)
            biases[name] = digest(p)
            variants[name] = (base, p)
        timings[f"outputs_{k}"] = sync_clock()-start
    save(out/"indexes.json", dict(indexes=indexes, bias_sha256=biases, calibration_seconds=timings,
                                  prior_seconds=prior_seconds))
    queries = questions(CACHE/"queries.npz")
    assert list(queries) == list(map(str,ids))
    scores, results = {}, {}
    for name,(base,path) in variants.items():
        values = np.fromfile(path,"<f4").astype(float) if path else None
        rows, secs = scan(matrices[base],np.array(ids),queries,protocol,values)
        by_key = {m: np.array([r["metrics"][m] for r in rows.values()]) for m in rows[str(ids[0])]["metrics"]}
        scores[name] = by_key["nDCG@5"]
        record = out/(name+"-rankings.json")
        save(record, rows)
        if name.startswith("zero_"):
            assert rows == load(out/(base+"-rankings.json"))
        results[name] = dict(base=base, mean={m:float(v.mean()) for m,v in by_key.items()},
                             first=int(np.sum(scores[name] == 1)), seconds=secs,
                             qps=float(len(ids)/np.median(secs)), sha256=digest(record),
                             index_bytes=indexes[base]["index_bytes"] + (path.stat().st_size if path else 0))
    pairs = [("magic","ward128")]
    for k in BUDGETS:
        base = f"ward{k}"
        pairs.append((base,"full"))
        pairs.extend((f"offset_{k}",other) for other in (base,f"compressed_{k}"))
    contrasts = {a+"_minus_"+b:contrast(scores[a], scores[b], topics, protocol["paired_bootstrap"])
                 for a,b in pairs}
    passed = passes([contrasts["offset_128_minus_"+b] for b in ("ward128","compressed_128")])
    save(out/"summary.json", dict(methods=results, contrasts=contrasts, numeric_gate=passed,
                                  peak_bytes=torch.cuda.max_memory_allocated()))
    print(passed, contrasts["offset_128_minus_ward128"], contrasts["offset_128_minus_compressed_128"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
