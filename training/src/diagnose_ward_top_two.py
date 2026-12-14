"""Fixed-checkpoint diagnostic. No training, tuning or changes to stored page vectors."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from run_ward_development import ROOT, ColPali, ColPaliProcessor, save


@torch.inference_mode()
def main(run, manifest_path, out):
    cfg = json.loads((ROOT / "training/configs/light-colpali-inspired-stage1.json").read_text(encoding="utf8"))
    rows = json.loads(manifest_path.read_text(encoding="utf8"))["dev"]
    report = json.loads((run / "report.json").read_text(encoding="utf8"))
    out.mkdir(parents=True, exist_ok=False)
    model = ColPali.from_pretrained(cfg["initialization"]["base_path"], local_files_only=True,
                                    torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.load_adapter(run / "adapter")
    model.to("cuda").eval()
    processor = ColPaliProcessor.from_pretrained(run / "adapter", local_files_only=True)
    pages = torch.from_numpy(np.fromfile(run / "trained-ward128/pages.fp16", dtype=np.float16)
                             .reshape(len(rows), 128, 128)).float()
    torch.set_num_threads(4)
    observations = []
    for i, row in enumerate(rows):
        batch = processor.process_queries([row["query"]], max_length=50).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = model(**batch)[0][batch.attention_mask[0].bool()].cpu().float()
        matches = (q @ pages.transpose(1, 2)).topk(2).values
        first = matches[:, :, 0].sum(1)
        gap = (matches[:, :, 0] - matches[:, :, 1]).sum(1)
        adjusted = first - 0.25 * gap
        def rank(scores):
            return scores.argsort(descending=True, stable=True).tolist().index(i) + 1
        original = rank(first)
        if original != report["results"]["trained-ward128"]["ranks"][i]:
            raise ValueError("Reloaded MaxSim rank differs")
        rival = first.masked_fill(torch.arange(len(rows)) == i, -torch.inf).argmax().item()
        observations.append(dict(query=row["query"], positive=i, rival=rival, rank=original,
            adjusted_rank=rank(adjusted), positive_gap=gap[i].item(), rival_gap=gap[rival].item()))
    save(out / "report.json", dict(weights=[0.75, 0.25], observations=observations))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
