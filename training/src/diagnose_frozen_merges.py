"""Attribute changes at the top-five boundary of the frozen Economics rankings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_economics_ward import GROUPS, ROOT, ColPali, ColPaliProcessor, read, save


@torch.inference_mode()
def main(source, output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / "training/configs/light-colpali-inspired-stage1.json").read_text(encoding="utf8"))
    init = cfg["initialization"]
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    model = ColPali.from_pretrained(init["base_path"], torch_dtype=torch.bfloat16,
                                    attn_implementation="sdpa", local_files_only=True)
    model.load_adapter(init["adapter_path"])
    model.to("cuda").eval()
    vectors, rankings, hashes = {}, {}, {}
    ids = np.array(json.loads((source / "full/ids.json").read_text()))
    assert len(set(ids)) == len(ids) == 452
    for name, k in [("full", 1024), ("ward128", 128)]:
        folder = source / name
        assert np.array_equal(ids, json.loads((folder / "ids.json").read_text()))
        path = folder / "pages.fp16"
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        vectors[name] = torch.from_numpy(np.fromfile(path, dtype=np.float16).reshape(452,k,128)).cuda().float()
        rankings[name] = json.loads((source / f"{name}-rankings.json").read_text())
    positive = {}
    for row in read("qrels", ["query-id","corpus-id","score"]):
        assert row["score"] == 2
        positive.setdefault(row["query-id"], set()).add(row["corpus-id"])
    intents = {int(q): g["intent_index"] for g in json.loads(GROUPS.read_text()) for q in g["query_ids"].values()}
    queries, pairs = [], []
    for row in read("queries", ["query-id","query","language"]):
        qid = row["query-id"]
        batch = processor.process_queries([row["query"]], max_length=50).to("cuda")
        mask = batch.attention_mask[0].bool()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = model(**batch)[0][mask].float()
        tokens = processor.tokenizer.convert_ids_to_tokens(batch.input_ids[0][mask].tolist())
        scores, maxima, ranks, metrics = {}, {}, {}, {}
        for name, pages in vectors.items():
            peaks = [(q @ block.transpose(1,2)).amax(-1) for block in pages.split(32)]
            score = torch.cat([p.sum(-1) for p in peaks]).cpu().numpy()
            order = np.lexsort((ids, -score))
            saved = rankings[name][str(qid)]
            assert ids[order[:100]].tolist() == saved["top100"]
            np.testing.assert_allclose(score[order[:100]], saved["scores"], rtol=0, atol=1e-5)
            ranks[name] = np.argsort(order) + 1
            maxima[name] = torch.cat(peaks).cpu().numpy()
            scores[name] = score
            metrics[name] = saved["metrics"]["nDCG@5"]
        left, right = ranks["full"], ranks["ward128"]
        outgoing = np.flatnonzero((left <= 5) & (right > 5))
        incoming = np.flatnonzero((right <= 5) & (left > 5))
        queries.append(dict(qid=qid, intent=intents[qid], language=row["language"], query=row["query"],
                            delta=metrics["ward128"]-metrics["full"], exchanged_slots=len(outgoing)))
        for i in outgoing:
            for j in incoming:
                pos_i, pos_j = ids[i] in positive[qid], ids[j] in positive[qid]
                if pos_i == pos_j:
                    continue
                p, u = (i,j) if pos_i else (j,i)
                ds = scores["ward128"] - scores["full"]
                fall, rise = float(-ds[p]), float(ds[u])
                full_margin = float(scores["full"][p] - scores["full"][u])
                compressed_margin = float(scores["ward128"][p] - scores["ward128"][u])
                residual = maxima["full"][p] - maxima["ward128"][p] + maxima["ward128"][u] - maxima["full"][u]
                assert abs(float(residual.sum()) - (full_margin - compressed_margin)) < 1e-4
                token = int(np.argmax(residual) if pos_i else np.argmin(residual))
                pairs.append(dict(qid=qid,intent=intents[qid],harmful=bool(pos_i),positive=int(ids[p]),
                    unjudged=int(ids[u]),full_margin=full_margin,ward_margin=compressed_margin,
                    positive_score_loss=fall,unjudged_score_gain=rise,
                    positive_ranks=[int(left[p]),int(right[p])],unjudged_ranks=[int(left[u]),int(right[u])],
                    token=tokens[token],token_index=token,token_margin_loss=float(residual[token])))
    assert len(queries) == 232 and len(set(intents.values())) == 58
    harmful = [v for v in pairs if v["harmful"]]
    mechanisms = Counter()
    for v in harmful:
        loss, gain = v["positive_score_loss"], v["unjudged_score_gain"]
        mechanisms["both" if min(loss,gain)>0 else "positive_loss_only" if loss>0 else
                   "unjudged_gain_only" if gain>0 else "tie"] += 1
    save(output / "queries.json", queries)
    save(output / "pairs.json", pairs)
    save(output / "summary.json", dict(index_sha256=hashes,verified_rankings=2*len(queries),
        harmful_pairs=len(harmful), beneficial_pairs=len(pairs)-len(harmful),
        queries_with_harm=len({v["qid"] for v in harmful}), intents_with_harm=len({v["intent"] for v in harmful}),
        harmful_mechanisms=dict(mechanisms), negative_ndcg_queries=sum(v["delta"] < -1e-12 for v in queries),
        positive_ndcg_queries=sum(v["delta"] > 1e-12 for v in queries),
        delta_ndcg5=np.mean([v["delta"] for v in queries]), source=str(source), command=__import__("sys").argv))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    main(args.source,args.output)
