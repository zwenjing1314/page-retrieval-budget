"""Exploratory full-corpus comparison on Economics using current token rules."""
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from run_ward_development import ROOT, ColPali, ColPaliProcessor, WardPool, page_representations, save

DATA = ROOT / "toolkit-repro/data/economics_reports_v2-76fe40166ba07b1bf50457f5c6057cacdd045f10"
GROUPS = ROOT / "toolkit-repro/records/ward2026-economics-20261110-205338-7d5c6c/analysis-final/intent-mapping.json"


def read(name, columns):
    path, = (DATA / name).glob("*.parquet")
    return pq.read_table(path, columns=columns).to_pylist()


def metrics(ranked, positives):
    result = {}
    hits = np.isin(ranked, list(positives))
    for k in (5, 10, 100):
        result[f"Recall@{k}"] = int(hits[:k].sum()) / len(positives)
        if k != 100:
            discounts = 1 / np.log2(2 + np.arange(k))
            result[f"nDCG@{k}"] = (discounts @ hits[:k]) / discounts[:len(positives)].sum()
    return result


@torch.inference_mode()
def evaluate(adapter, processor, init, pages, queries, qrels, groups, out, trained):
    model = ColPali.from_pretrained(init["base_path"], local_files_only=True,
                                    torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.load_adapter(str(adapter))
    model.to("cuda").eval()
    variants = {"ward128": WardPool(128)}
    if not trained:
        variants["full"] = None
    indexes = {}
    for name in variants:
        folder = out / name
        folder.mkdir(parents=True)
        shape = (len(pages), 128 if name == "ward128" else 1024, 128)
        save(folder / "ids.json", [r["corpus-id"] for r in pages])
        save(folder / "layout.json", dict(shape=shape, dtype="float16", order="C"))
        indexes[name] = np.memmap(folder / "pages.fp16", shape=shape, mode="w+", dtype=np.float16)
    for i in range(0, len(pages), 2):
        imgs = [Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") for r in pages[i:i+2]]
        batch = processor.process_images(imgs).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(**batch)
        for name, pool in variants.items():
            d = page_representations(raw, {"doc_"+key: v for key, v in batch.items()},
                                     model.config.image_token_index, pool)
            if not d.isfinite().all():
                raise ValueError("Invalid page vectors")
            indexes[name][i:i+len(imgs)] = d.half().cpu().numpy()
    for index in indexes.values():
        index.flush()
    encoded = []
    for row in queries:
        batch = processor.process_queries([row["query"]], max_length=50).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = model(**batch)[0][batch.attention_mask[0].bool()].float()
        encoded.append(q)
    del model
    ids = np.array([row["corpus-id"] for row in pages])
    reports = {}
    for name in variants:
        vectors = torch.from_numpy(indexes[name]).to(device="cuda", dtype=torch.float32)
        methods = [name, "ward128-top-two"] if trained else [name]
        results = {method: {} for method in methods}
        for row, q in zip(queries, encoded):
            scores = {method: [] for method in methods}
            for block in vectors.split(32):
                sim = q @ block.transpose(1, 2)
                if trained:
                    best = sim.topk(2).values
                    scores[name].append(best[..., 0].sum(-1))
                    scores["ward128-top-two"].append((0.75*best[..., 0] + 0.25*best[..., 1]).sum(-1))
                else:
                    scores[name].append(sim.amax(-1).sum(-1))
            qid = row["query-id"]
            for method, parts in scores.items():
                score = torch.cat(parts).cpu().numpy()
                if not np.isfinite(score).all():
                    raise ValueError("Invalid score")
                order = np.lexsort((ids, -score))
                ranked = ids[order]
                results[method][str(qid)] = dict(metrics=metrics(ranked, qrels[qid]),
                    top100=ranked[:100].tolist(), scores=score[order[:100]].tolist())
        folder = out / name
        sizes = {n: (folder / n).stat().st_size for n in ("pages.fp16", "ids.json", "layout.json")}
        for method, rows in results.items():
            save(out / (method + "-rankings.json"), rows)
            intents = [{metric: np.mean([rows[q]["metrics"][metric] for q in g["query_ids"].values()])
                        for metric in next(iter(rows.values()))["metrics"]} for g in groups]
            reports[method] = dict(index_files=sizes, index_bytes=sum(sizes.values()), per_intent=intents,
                mean={metric: np.mean([v[metric] for v in intents]) for metric in intents[0]})
    save(out / "report.json", reports)


def main(adapter, out):
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((DATA / "download-manifest.json").read_text())
    for file in manifest["files"]:
        with (DATA / file["path"]).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == file["sha256"]
    pages = sorted(read("corpus", ["corpus-id", "image"]), key=lambda r:r["corpus-id"])
    queries = read("queries", ["query-id", "query"])
    qrels = {}
    for r in read("qrels", ["query-id", "corpus-id", "score"]):
        assert r["score"] == 2
        qrels.setdefault(r["query-id"], set()).add(r["corpus-id"])
    groups = json.loads(GROUPS.read_text())
    assert (len(pages), len(queries), len(groups), sum(map(len, qrels.values()))) == (452, 232, 58, 3628)
    init = json.loads((ROOT / "training/configs/light-colpali-inspired-stage1.json").read_text(encoding="utf8"))["initialization"]
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    torch.set_num_threads(4)
    for trained, weights in [(False, init["adapter_path"]), (True, adapter)]:
        evaluate(weights, processor, init, pages, queries, qrels, groups,
                 out / ("trained" if trained else "frozen"), trained)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
