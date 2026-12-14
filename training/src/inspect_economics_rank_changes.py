"""Explain two English rank changes using the fixed checkpoint and stored index."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from evaluate_economics_ward import ROOT, read, save, ColPali, ColPaliProcessor


@torch.inference_mode()
def main(run, adapter, output):
    original, changed = [json.loads((run / "trained" / f"{method}-rankings.json").read_text())
                         for method in ("ward128", "ward128-top-two")]
    qs = {str(q["query-id"]):q["query"] for q in read("queries", ["query-id","language","query"])
          if q["language"].lower() in ("english","en")}
    assert len(qs) == 58
    rels = {}
    for row in read("qrels", ["query-id","corpus-id"]):
        rels.setdefault(str(row["query-id"]),set()).add(row["corpus-id"])
    def delta(q):
        return changed[q]["metrics"]["nDCG@5"] - original[q]["metrics"]["nDCG@5"]
    init = json.loads((ROOT / "training/configs/light-colpali-inspired-stage1.json").read_text(encoding="utf8"))["initialization"]
    model = ColPali.from_pretrained(init["base_path"], torch_dtype=torch.bfloat16,
                                    local_files_only=True, attn_implementation="sdpa")
    model.load_adapter(str(adapter))
    model.to("cuda").eval()
    processor = ColPaliProcessor.from_pretrained(str(adapter), local_files_only=True)
    folder = run / "trained/ward128"
    ids = json.loads((folder / "ids.json").read_text())
    vectors = np.memmap(folder / "pages.fp16", shape=(len(ids),128,128), mode="r", dtype=np.float16)
    result = []
    for qid in [max(qs,key=delta), min(qs,key=delta)]:
        batch = processor.process_queries([qs[qid]], max_length=50).to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            query = model(**batch)[0].float().cpu()
        tokens = processor.tokenizer.convert_ids_to_tokens(batch.input_ids[0].tolist())
        examples = []
        for page in sorted(set(original[qid]["top100"][:5]) | set(changed[qid]["top100"][:5])):
            page_vectors = torch.from_numpy(vectors[ids.index(page)].astype(np.float32))
            values, ix = (query @ page_vectors.T).topk(2)
            gaps = values[:,0] - values[:,1]
            j = int(gaps.argmax())
            examples.append(dict(page=page, relevant=page in rels[qid],
                before=original[qid]["top100"].index(page)+1, after=changed[qid]["top100"].index(page)+1,
                gap_sum=float(gaps.sum()), largest_gap_token=tokens[j], largest_gap=float(gaps[j]),
                cosine_between_its_top_two=float(torch.nn.functional.cosine_similarity(
                    page_vectors[ix[j,0]], page_vectors[ix[j,1]],dim=0))))
        result.append(dict(query_id=qid,query=qs[qid],delta=delta(qid),pages=examples))
    if output.exists():
        raise FileExistsError(output)
    save(output,result)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
