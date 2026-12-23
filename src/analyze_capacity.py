"""Trace exact MaxSim scores back to full patches and Euclidean Ward clusters."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import linkage
import torch

from training.src.compression import exact_k_labels
from .dataset.economics import read_manifest
from .encode_economics import save
from .evaluation.cases import compare_budgets, select_examples, token_influence
from .evaluation.ranking import rank
from .utils.files import digest, load


def query_pieces(processor, text):
    batch = processor.process_queries([text], max_length=50)
    ids = batch.input_ids[0][batch.attention_mask[0].bool()].tolist()
    tokenizer = processor.tokenizer
    prefix = tokenizer.bos_token + processor.query_prefix
    whole = prefix + text + processor.query_augmentation_token * 10 + "\n"
    info = tokenizer(whole, return_offsets_mapping=True)
    if ids != info.input_ids:
        raise ValueError("Token boundaries differ from the processor")
    body = [i for i, (a, b) in enumerate(info.offset_mapping)
            if a < len(prefix)+len(text) and b > len(prefix) and a < b]
    return tokenizer.convert_ids_to_tokens(ids), body


def recover_labels(page, representatives):
    """Match the deterministic reconstruction against every stored coordinate."""
    x = page / page.norm(dim=1, keepdim=True)
    tree = linkage(x.cpu().double().numpy(), method="ward", metric="euclidean")
    labels = torch.as_tensor(exact_k_labels(tree, len(x), len(representatives)), device=x.device)
    counts = torch.bincount(labels)
    means = torch.zeros_like(representatives).index_add_(0, labels, x) / counts[:, None]
    rebuilt = (means / means.norm(dim=1, keepdim=True)).half().float()
    if not torch.equal(rebuilt, representatives):
        raise ValueError("Cluster labels cannot be attributed to this index")
    return labels.cpu().numpy()


def scan(q, index, ids, positions, record):
    scores, keep = [], {}
    for start in range(0, len(index), 32):
        block = index[start:start+32]
        sim = q @ block.transpose(1, 2)
        peaks = sim.amax(-1)
        scores.append(peaks.sum(-1))
        for i in positions:
            if start <= i < start+len(block):
                values = sim[i-start]
                keep[i] = (peaks[i-start].cpu().numpy(), values.argmax(-1).cpu().numpy(),
                           (values == peaks[i-start, :, None]).sum(1).cpu().numpy())
    scores = torch.cat(scores).cpu().numpy()
    order = rank(ids, scores, len(ids))
    assert ids[order[:100]].tolist() == record["top100"]
    np.testing.assert_allclose(scores[order[:100]], record["scores"], atol=1e-5, rtol=0)
    return scores, np.argsort(order)+1, keep


def trace(example, query, tokens, body, ids, matrices, rankings, labels):
    positions = [int(np.flatnonzero(ids == page)[0]) for page in example["pair"]]
    assert len(query) == len(tokens)
    old, new = [scan(query, matrix, ids, positions, rows[example["qid"]])
                for matrix, rows in zip(matrices, rankings)]
    pos, other = positions
    def margin(scores):
        return float(scores[pos]) - float(scores[other])
    changes = [new[2][i][0].astype(float)-old[2][i][0] for i in positions]
    delta = changes[0]-changes[1]
    assert abs(delta.sum() - (margin(new[0])-margin(old[0]))) < 1e-5
    main = token_influence(example["kind"], delta, range(len(tokens)))
    lexical = token_influence(example["kind"], delta, body)
    pages = []
    for i in positions:
        pages.append(dict(page=int(ids[i]), full_rank=int(old[1][i]), ward_rank=int(new[1][i]),
                          full_score=float(old[0][i]), ward_score=float(new[0][i]),
                          full_matches=old[2][i][1].tolist(), ward_matches=new[2][i][1].tolist(),
                          full_ties=old[2][i][2].tolist(), ward_ties=new[2][i][2].tolist(),
                          full_peaks=old[2][i][0].tolist(), ward_peaks=new[2][i][0].tolist(),
                          labels=labels[i].tolist()))
    return dict(example, full_margin=margin(old[0]), ward_margin=margin(new[0]), tokens=tokens,
                contribution=delta.tolist(), primary=main, body=body, body_primary=lexical, pages=pages)


@torch.inference_mode()
def analyze(output, root):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load("configs/verification.json")
    sys.path.insert(0, str(Path(cfg["upstream"]).resolve()))
    from colpali_engine.models import ColPaliProcessor

    output.mkdir(parents=True, exist_ok=False)
    paths = load(cfg["reference_inputs"])
    init = load(cfg["model_initialization_from"])["initialization"]
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    data = Path(cfg["economics"])
    _, ids, languages, groups, _ = read_manifest(dict(paths, economics=data))
    intents = {str(q): g["intent_index"] for g in groups for q in g["query_ids"].values()}
    ids = np.array(ids)
    corpus, = (data / "queries").glob("*.parquet")
    texts = {str(r["query-id"]): r["query"] for r in pq.read_table(corpus, columns=["query-id", "query"]).to_pylist()}
    judgments, = (data / "qrels").glob("*.parquet")
    positives = defaultdict(set)
    for r in pq.read_table(judgments, columns=["query-id", "corpus-id"]).to_pylist():
        positives[str(r["query-id"])].add(r["corpus-id"])
    cache = root / "economics-embeddings"
    meta = load(cache / "encoding.json")
    assert all(digest(cache / p) == v for p, v in meta["sha256"].items())
    assert load(cache / "ids.json") == ids.tolist()
    raw = np.load(cache / "pages.npy", mmap_mode="c")
    sources = [Path("src/analyze_capacity.py"), Path("src/evaluation/cases.py"), cache / "encoding.json"]
    curves, intent_scores, examples, stats = {}, {}, [], {}
    full_digest = None
    with np.load(cache / "queries.npz") as queries:
        for k in (34, 64, 128):
            folder = root / f"economics-fixed-{k}"
            sources.append(folder / "summary.json")
            summary = load(folder / "summary.json")
            methods = summary["methods"]
            assert load(folder / "settings.json")["encoding"] == meta
            assert methods[f"ward{k}"]["deterministic_ward_pages_verified"] == len(ids)
            if full_digest is None:
                full_digest = methods["full"]["rankings_sha256"]
            assert methods["full"]["rankings_sha256"] == full_digest
            curves[k] = dict(methods=methods, random=summary["random"])
            scores = {}
            for name, report in methods.items():
                vals = load(folder / (name+"-metrics.json"))["per_intent"]
                key = "ward" if name.startswith("ward") else name
                scores[key] = np.array([row["nDCG@5"] for row in vals])
                assert abs(scores[key].mean() - report["mean"]["nDCG@5"]) < 1e-12
            scores["random_mean"] = np.mean([scores.pop(f"random_{seed}") for seed in range(3)], axis=0)
            intent_scores[k] = scores
            matrices, rankings = [], []
            for name in ("full", f"ward{k}"):
                path = folder / name / "pages.fp16"
                ranks = folder / (name+"-rankings.json")
                assert digest(path) == methods[name]["vectors_sha256"]
                assert load(path.parent / "ids.json") == ids.tolist()
                assert digest(ranks) == methods[name]["rankings_sha256"]
                matrices.append(torch.from_numpy(np.fromfile(path, np.float16).reshape(len(ids), -1, 128)).cuda().float())
                rankings.append(load(ranks))
            chosen, records, counts = select_examples(*rankings, positives, intents, languages)
            save(output / f"queries-{k}.json", records)
            stats[k] = counts
            print(k, counts, flush=True)
            for row in chosen:
                labels = {}
                try:
                    previous = torch.are_deterministic_algorithms_enabled()
                    torch.use_deterministic_algorithms(True)
                    for pid in row["pair"]:
                        i = int(np.flatnonzero(ids == pid)[0])
                        labels[i] = recover_labels(torch.from_numpy(raw[i]).cuda(), matrices[1][i])
                finally:
                    torch.use_deterministic_algorithms(previous)
                qid = row["qid"]
                text = texts[qid]
                result = trace(row, torch.from_numpy(queries[qid]).cuda(), *query_pieces(processor, text),
                               ids, matrices, rankings, labels)
                examples.append(dict(result, query=text, k=k))
    boot = load(root / "reference-audit/protocol.json")["paired_bootstrap"]
    save(output / "examples.json", examples)
    save(output / "analysis.json", dict(command=sys.argv, counts=stats, curves=curves,
         paired=compare_budgets(intent_scores, boot), sha256={str(p):digest(p) for p in sources}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.output, Path("runs"))
