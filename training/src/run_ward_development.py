"""Matched single-stage retrieval on a predeclared original-image development split."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import TrainingArguments, set_seed

from smoke_train import (ColPali, ColPaliProcessor, ColbertPairwiseCELoss, CompressionTrainer,
                         ROOT, VisualRetrieverCollator, AuditCallback)
from compression import WardPool, maxsim, page_representations, select_query_tokens


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


class OriginalPages:
    def __init__(self, rows, folder):
        self.rows = rows
        self.folder = folder
        for row in rows:
            if hashlib.sha256((folder / row["image"]).read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Page digest mismatch")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.folder / row["image"]) as image:
            return dict(image=image.convert("RGB"), query=row["query"])


@torch.inference_mode()
def evaluate(model, processor, dataset, folder, k):
    folder.mkdir()
    model.eval()
    vectors, queries = [], []
    pool = WardPool(k) if k else None
    for row in dataset:
        page = processor.process_images([row["image"]]).to("cuda")
        query = processor.process_queries([row["query"]], max_length=50).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, q = model(**page), model(**query)
        docs = page_representations(d, {"doc_" + n: v for n, v in page.items()},
                                    model.config.image_token_index, pool)
        vectors.append(docs.cpu().half())
        queries.append(select_query_tokens(q, {"query_" + n: v for n, v in query.items()},
                                           "attention-only").cpu())
    pages = torch.cat(vectors)
    if not pages.isfinite().all():
        raise ValueError("Nonfinite stored vectors")
    pages.numpy().tofile(folder / "pages.fp16")
    ids = [row["image_filename"] for row in dataset.rows]
    save(folder / "ids.json", ids)
    save(folder / "layout.json", dict(shape=list(pages.shape), dtype="float16", order="C"))
    sizes = {name: (folder / name).stat().st_size for name in ["pages.fp16", "ids.json", "layout.json"]}
    stored = torch.from_numpy(np.fromfile(folder / "pages.fp16", dtype=np.float16).reshape(pages.shape))
    ranks = []
    rankings = []
    for i, query in enumerate(queries):
        scores = maxsim(query, stored).flatten()
        if not scores.isfinite().all():
            raise ValueError("Nonfinite retrieval scores")
        ranked = scores.argsort(descending=True, stable=True).tolist()
        ranks.append(1 + ranked.index(i))
        rankings.append(dict(query=dataset.rows[i]["query"], positive=i, ranked=ranked, scores=scores.tolist()))
    metrics = {f"nDCG@{n}": np.mean([1/math.log2(r+1) if r <= n else 0 for r in ranks])
               for n in (5, 10)}
    metrics.update({f"Recall@{n}": np.mean(np.array(ranks) <= n) for n in (1, 5, 10)})
    save(folder / "rankings.json", rankings)
    return dict(metrics=metrics, ranks=ranks, index_files=sizes, total_bytes=sum(sizes.values()))


def main(manifest_path, out):
    protocol = ROOT / "training/configs/ward128-development-20261204.json"
    cfg = json.loads(protocol.read_text())
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    assert manifest["config_sha256"] == hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert manifest["shard_sha256"] == cfg["sha256"]
    init = json.loads((ROOT / cfg["model_config"]).read_text(encoding="utf8"))["initialization"]
    train = OriginalPages(manifest["train"], manifest_path.parent)
    dev = OriginalPages(manifest["dev"], manifest_path.parent)
    assert (len(train), len(dev)) == (cfg["train"], cfg["dev"])
    for key in ["document", "rgb_sha256", "query"]:
        assert len({r[key] for r in train.rows + dev.rows}) == len(train) + len(dev)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "inputs.json", dict(args=sys.argv, config=cfg, manifest_sha256=hashlib.sha256(
        manifest_path.read_bytes()).hexdigest(), driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    set_seed(cfg["seed"])
    torch.set_num_threads(4)
    model = ColPali.from_pretrained(init["base_path"], local_files_only=True, torch_dtype=torch.bfloat16,
                                    attn_implementation="sdpa")
    model.load_adapter(init["adapter_path"], is_trainable=True)
    model.to("cuda")
    processor = ColPaliProcessor.from_pretrained(init["adapter_path"], local_files_only=True)
    collator = VisualRetrieverCollator(processor, max_length=50)
    results = {}
    for name, k in [("frozen-full", 0), ("frozen-ward128", cfg["k"])]:
        results[name] = evaluate(model, processor, dev, out / name, k)
        save(out / "controls.json", results)
    args = TrainingArguments(output_dir=str(out / "trainer"), max_steps=cfg["steps"],
        per_device_train_batch_size=cfg["microbatch"], gradient_accumulation_steps=cfg["accumulation"],
        learning_rate=cfg["learning_rate"], lr_scheduler_type="constant", weight_decay=0,
        warmup_steps=0, optim="adamw_torch", logging_steps=1, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=cfg["seed"], data_seed=cfg["seed"], bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0, disable_tqdm=True)
    audit = AuditCallback()
    trainer = CompressionTrainer(model=model, args=args, train_dataset=train, data_collator=collator,
        loss_func=ColbertPairwiseCELoss(), is_vision_model=True, callbacks=[audit],
        image_token_id=model.config.image_token_index, k=cfg["k"], query_policy="attention-only")
    run = trainer.train()
    assert trainer.state.global_step == cfg["steps"] and math.isfinite(run.training_loss)
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    model.save_pretrained(out / "adapter")
    processor.save_pretrained(out / "adapter")
    results["trained-ward128"] = evaluate(model, processor, dev, out / "trained-ward128", cfg["k"])
    save(out / "report.json", dict(results=results, training=run.metrics,
         cuda_peak_allocated=torch.cuda.max_memory_allocated(),
         training_pool_seconds=sum(trainer.pool.timings), optimizer_steps=len(audit.steps)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
