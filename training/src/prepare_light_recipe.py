"""CPU preflight and command compiler. Never loads model weights or starts training."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/upstream/colpali"))
os.environ["HF_HUB_OFFLINE"] = "1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(recipe):
    if recipe["purpose"] != "stage1_correctness_only" or recipe["formal_training_launch_ready"]:
        raise ValueError("This driver only prepares correctness runs")
    # These values are implemented by smoke_train.py, not inferred from paper defaults.
    fixed = dict(steps=2, seed=20261116, microbatch=2, gradient_accumulation=1,
                 world_size=1, samples_per_optimizer_update=2, negative_candidates_per_query=1,
                 optimizer="adamw_torch", scheduler="constant", warmup_steps=0, weight_decay=0.0)
    for key, value in fixed.items():
        if recipe["smoke"][key] != value:
            raise ValueError(f"Unsupported smoke setting: {key}")
    rep = recipe["paired_representation"]
    if (rep["patches"], rep["dimension"], rep["full_k"], rep["compressed_k"], rep["query_policy"]) != (1024, 128, 1024, 256, "attention-only"):
        raise ValueError("This preflight is scoped to the registered Ward256 paired recipe")
    if recipe["smoke"]["learning_rate"] != 5e-4:
        raise ValueError("Registered LR changed")
    if recipe["execution_order"] != ["upstream", "matched-full", "compressed"]:
        raise ValueError("Unexpected validation sequence")
    source = ROOT / "training/upstream/colpali"
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    if actual != recipe["source_commit"] or dirty:
        raise ValueError("Upstream source identity changed")
    init = recipe["initialization"]
    adapter = ROOT / init["adapter_path"]
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    for key, expected in [("r", 32), ("lora_alpha", 32), ("lora_dropout", 0.1),
                          ("base_model_name_or_path", init["base_id"])]:
        if config[key] != expected:
            raise ValueError(f"Adapter setting changed: {key}")
    if config["target_modules"] != r"(.*(language_model).*(down_proj|gate_proj|up_proj|k_proj|q_proj|v_proj|o_proj).*$|.*(custom_text_proj).*$)":
        raise ValueError("Unexpected adapter target scope")
    manifest_path = ROOT / recipe["data"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["revision"] != recipe["data"]["dataset_revision"] or len(manifest["rows"]) != 4:
        raise ValueError("Fixture identity changed")
    pages = set()
    for row in manifest["rows"]:
        path = manifest_path.parent / row["image"]
        if sha(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise ValueError("Fixture image bytes changed")
        pages.add((row["source"], row["image_filename"]))
    if len(pages) != 4:
        raise ValueError("Duplicate positive page in correctness fixture")
    return manifest, manifest_path, config


def probes(recipe, manifest, manifest_path, out):
    import torch
    from PIL import Image
    from colpali_engine.models import ColPaliProcessor
    from colpali_engine.collators import VisualRetrieverCollator
    from colpali_engine.loss.late_interaction_losses import ColbertPairwiseCELoss
    from compression import WardPool, select_query_tokens, page_representations
    torch.set_num_threads(4)
    torch.manual_seed(20261116)
    processor = ColPaliProcessor.from_pretrained(ROOT / recipe["initialization"]["adapter_path"], local_files_only=True)
    collator = VisualRetrieverCollator(processor, max_length=50)
    examples = []
    for row in manifest["rows"][:2]:
        with Image.open(manifest_path.parent / row["image"]) as im:
            examples.append(dict(query=row["query"], image=im.convert("RGB")))
    inputs = collator(examples)
    image_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    image_count = (inputs["doc_input_ids"] == image_id).sum(-1)
    assert image_count.tolist() == [1024, 1024]
    qout = torch.randn(*inputs["query_input_ids"].shape, 128, requires_grad=True)
    dout = torch.randn(*inputs["doc_input_ids"].shape, 128, requires_grad=True)
    q = select_query_tokens(qout, inputs, "attention-only")
    attention = inputs["query_attention_mask"].bool()
    torch.testing.assert_close(q, qout * attention[..., None])
    assert torch.count_nonzero(q[~attention]) == 0
    full = page_representations(dout, inputs, image_id)
    compressed = page_representations(dout, inputs, image_id, WardPool(256))
    assert full.shape == (2, 1024, 128) and compressed.shape == (2, 256, 128)
    loss = ColbertPairwiseCELoss()(q, compressed)
    loss.backward()
    assert torch.isfinite(loss) and dout.grad is not None and torch.isfinite(dout.grad).all()
    patch_mask = (inputs["doc_input_ids"] == image_id) & inputs["doc_attention_mask"].bool()
    assert dout.grad[patch_mask].abs().sum() > 0 and torch.count_nonzero(dout.grad[~patch_mask]) == 0
    # A negative in another microbatch changes the full-batch loss and gradients.
    query = torch.nn.functional.normalize(torch.randn(4, 3, 8), dim=-1).requires_grad_()
    docs = torch.nn.functional.normalize(torch.randn(4, 5, 8), dim=-1).requires_grad_()
    criterion = ColbertPairwiseCELoss()
    whole = criterion(query, docs)
    accumulated = (criterion(query[:2], docs[:2]) + criterion(query[2:], docs[2:])) / 2
    whole_grad = torch.autograd.grad(whole, query, retain_graph=True)[0]
    accumulated_grad = torch.autograd.grad(accumulated, query)[0]
    assert not torch.allclose(whole, accumulated)
    assert not torch.allclose(whole_grad, accumulated_grad)
    long_query = processor.process_queries(["retrieval " * 120], max_length=50)
    assert long_query.input_ids.shape[1] > 50
    raw_files = {}
    for name, tensor in [("full", full), ("compressed", compressed)]:
        path = out / f"synthetic-{name}-one-page.fp16"
        tensor[0].detach().half().numpy().tofile(path)
        raw_files[name] = path.stat().st_size
    assert raw_files == {"full": 262144, "compressed": 65536}
    return dict(status="passed_cpu_preflight_only", real_encoder_loaded=False, training_started=False,
                image_patches=image_count.tolist(), page_sequence_length=inputs["doc_input_ids"].shape[1],
                query_valid_lengths=attention.sum(-1).tolist(),
                attention_valid_low_ids=((inputs["query_input_ids"] < 4) & attention).sum(-1).tolist(),
                long_query_length_with_max_length_50=long_query.input_ids.shape[1],
                synthetic_full_shape=list(full.shape), synthetic_compressed_shape=list(compressed.shape),
                live_patch_gradient_l1=float(dout.grad[patch_mask].abs().sum()),
                excluded_page_token_gradient_l1=float(dout.grad[~patch_mask].abs().sum()),
                synthetic_pool_loss=float(loss.detach()), raw_vector_file_bytes=raw_files,
                negative_pool_probe=dict(full_batch_4_loss=float(whole.detach()),
                                         two_microbatch_2_mean_loss=float(accumulated.detach()),
                                         query_gradient_max_difference=float((whole_grad-accumulated_grad).abs().max())),
                limitations=["Synthetic embedding backward only, no encoder optimizer step",
                             "Raw synthetic vector files exclude required index metadata",
                             "New real-model recipe, Linux and formal retrieval remain unverified"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="training/configs/light-colpali-inspired-stage1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    recipe_path = ROOT / args.recipe
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    out = (ROOT / args.output).resolve()
    out.relative_to(ROOT / "training/runs")
    out.mkdir(parents=True, exist_ok=False)
    try:
        manifest, manifest_path, adapter_config = validate(recipe)
        report = probes(recipe, manifest, manifest_path, out)
        commands = []
        for mode in recipe["execution_order"]:
            run = out / (mode + "-real")
            command = [sys.executable, "-X", "utf8", "-B", "training/src/smoke_train.py",
                       "--mode", mode, "--output", str(run), "--device", "cuda", "--steps", "2",
                       "--learning-rate", str(recipe["smoke"]["learning_rate"]),
                       "--base", str(ROOT / recipe["initialization"]["base_path"]),
                       "--adapter", str(ROOT / recipe["initialization"]["adapter_path"]),
                       "--data", str(manifest_path), "--k", "256", "--query-policy", "attention-only"]
            guarded = [sys.executable, "-X", "utf8", "-B", "training/run_guard.py", "--record",
                       str(out / (mode + "-process")), "--seconds", "900", "--", *command]
            commands.append(dict(variant=mode, cwd=str(ROOT), argv=guarded,
                                 run_status="not_started", requires_previous_pass=mode != "upstream"))
        files = [recipe_path, manifest_path, ROOT / recipe["initialization"]["adapter_path"] / "adapter_config.json"]
        files += [Path(__file__).parent / n for n in ["prepare_light_recipe.py", "smoke_train.py", "trainer.py", "compression.py"]]
        report.update(wall_seconds=time.perf_counter()-started, command=sys.argv,
                      source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                      packages={name: importlib.metadata.version(name) for name in
                                ["torch", "transformers", "peft", "accelerate", "datasets", "numpy", "scipy"]},
                      platform=sys.platform, formal_training_launch_ready=False)
        (out / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "commands-not-executed.json").write_text(json.dumps(commands, indent=2), encoding="utf-8")
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    except Exception:
        import traceback
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
