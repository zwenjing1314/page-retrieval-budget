"""Query-informed local cut feasibility on previously registered harmful boundary pairs."""
import hashlib
import io
from PIL import Image
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import linkage
from evaluate_economics_ward import ROOT, ColPali, ColPaliProcessor, read, save


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


@torch.inference_mode()
def main(frozen, previous, out):
    out.mkdir(parents=True, exist_ok=False)
    summary = load(previous / "summary.json")
    pages = {}
    ids = load(frozen / "full/ids.json")
    assert ids == load(frozen / "ward128/ids.json")
    for kind, k in [("full", 1024), ("ward128", 128)]:
        path = frozen / kind / "pages.fp16"
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == summary["index_sha256"][kind]
        pages[k] = np.memmap(path, dtype=np.float16, mode="r", shape=(len(ids), k, 128))
    source = load(ROOT / "training/configs/light-colpali-inspired-stage1.json")["initialization"]
    model = ColPali.from_pretrained(source["base_path"], torch_dtype=torch.bfloat16,
                                    local_files_only=True, attn_implementation="sdpa")
    model.load_adapter(source["adapter_path"])
    model.to("cuda").eval()
    proc = ColPaliProcessor.from_pretrained(source["adapter_path"], local_files_only=True)
    questions = {r["query-id"]: r["query"] for r in read("queries", ["query-id", "query"])}
    torch.set_num_threads(2)

    @lru_cache(None)
    def encode(qid):
        batch = proc.process_queries([questions[qid]], max_length=50).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch)[0][batch.attention_mask[0].bool()].float().cpu()

    corpus = sorted(read("corpus", ["corpus-id", "image"]), key=lambda row: row["corpus-id"])
    assert [r["corpus-id"] for r in corpus] == ids

    @lru_cache(None)
    def cuts(pid):
        i = ids.index(pid)
        start = i - i % 2
        imgs = [Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") for r in corpus[start:start+2]]
        batch = proc.process_images(imgs).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(**batch)
        mask = (batch.input_ids == model.config.image_token_index) & batch.attention_mask.bool()
        x = raw[i-start][mask[i-start]].float()
        assert np.array_equal(x.half().cpu().numpy(), pages[1024][i])
        x = (x / x.norm(dim=-1, keepdim=True)).cpu()
        tree = linkage(x.double().numpy(), method="ward", metric="euclidean")
        leaves = [[j] for j in range(len(x))]
        active = set(range(len(x)))
        for step, (a, b, _, _) in enumerate(tree[:897]):
            a, b = int(a), int(b)
            if step == 896:
                baseline = sorted(active, key=lambda node: min(leaves[node]))
            leaves.append(leaves[a] + leaves[b])
            active.difference_update([a, b])
            active.add(1024 + step)
        def representative(node):
            v = x[sorted(leaves[node])].mean(0)
            return (v / v.norm()).half().float()
        stored = torch.from_numpy(pages[128][i].astype(np.float32))
        err = float((torch.stack([representative(n) for n in baseline]) - stored).abs().max())
        assert err < 0.001, (pid, err)
        # Keep original stored rows for untouched branches.
        parent = 1024 + 896
        remaining = [n for n in baseline if n in active]
        base = torch.stack([stored[baseline.index(n)] for n in remaining] + [representative(parent)])
        children = [(j, n, torch.stack([representative(int(c)) for c in tree[n-1024,:2]]))
                    for j, n in enumerate(remaining) if n >= 1024]
        assert len(base) == 127
        return stored, base, children, err

    @lru_cache(None)
    def probe(qid, pid):
        q = encode(qid)
        stored, base, children, err = cuts(pid)
        old = float((q @ stored.T).amax(1).sum())
        sim = q @ base.T
        peaks, ix = sim.topk(2)
        best, branch = old, None
        for j, node, reps in children:
            other = torch.where(ix[:,0] == j, peaks[:,1], peaks[:,0])
            score = float(torch.maximum(other, (q @ reps.T).amax(1)).sum())
            if score > best:
                best, branch = score, node
        return old, best-old, branch, err

    rows = []
    pairs = [r for r in load(previous / "pairs.json") if r["harmful"]]
    for row in pairs:
        qid, pid = row["qid"], row["positive"]
        old, gain, branch, err = probe(qid, pid)
        competitor = torch.from_numpy(pages[128][ids.index(row["unjudged"])].astype(np.float32))
        margin = old - float((encode(qid) @ competitor.T).amax(1).sum())
        assert abs(margin - row["ward_margin"]) < 1e-4
        rows.append(dict(qid=qid, intent=row["intent"], positive=pid, unjudged=row["unjudged"],
                         original_margin=margin, max_gain=gain, split_node=branch,
                         recovered=margin+gain>1e-4, max_rebuild_error=err))
    save(out / "pairs.json", rows)
    fixed = [r for r in rows if r["recovered"]]
    save(out / "summary.json", dict(pairs=len(rows), recovered=len(fixed),
         affected_queries=len({r["qid"] for r in rows}), recovered_queries=len({r["qid"] for r in fixed}),
         affected_intents=len({r["intent"] for r in rows}), recovered_intents=len({r["intent"] for r in fixed}),
         median_gain=float(np.median([r["max_gain"] for r in rows])),
         max_rebuild_error=max(r["max_rebuild_error"] for r in rows),
         scope="Known query and positive page; competitor unchanged. One fixed merge, one oracle split. No deployable retrieval metric.",
         argv=sys.argv, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
