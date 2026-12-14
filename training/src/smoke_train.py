"""Run upstream Trainer first, then the compression adapter in separate runs.

Tiny mode tests the actual upstream ColPali class with random small weights;
it does NOT validate ColPali-v1.3 or retrieval quality. Real mode loads the
existing fixed base and adapter without modifying their source directories.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import gc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/upstream/colpali"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
import torch
from transformers import PaliGemmaConfig, TrainingArguments, TrainerCallback, set_seed
from peft import LoraConfig, get_peft_model, PeftModel
from colpali_engine.models import ColPali, ColPaliProcessor
from colpali_engine.collators import VisualRetrieverCollator
from colpali_engine.trainer.contrastive_trainer import ContrastiveTrainer
from colpali_engine.loss.late_interaction_losses import ColbertPairwiseCELoss
from trainer import CompressionTrainer
from compression import maxsim


def frozen_digest(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class AuditCallback(TrainerCallback):
    def __init__(self): self.steps = []; self.start = time.perf_counter()
    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        gradients = {n: float(p.grad.detach().float().norm()) for n, p in model.named_parameters()
                     if p.requires_grad and p.grad is not None}
        if not gradients or not all(__import__('math').isfinite(v) for v in gradients.values()) or max(gradients.values()) <= 0:
            raise RuntimeError("No finite nonzero trainable gradient")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Frozen parameter acquired a gradient")
        self.steps.append(dict(step=state.global_step, elapsed_seconds=time.perf_counter()-self.start,
                               nonzero_gradient_tensors=sum(v>0 for v in gradients.values()),
                               gradient_norms=gradients))


def tiny_inputs():
    # 256 visual tokens, actual upstream ColPali / PaliGemma forward.
    rows = []
    for i in range(4):
        ids = torch.tensor([511]*256 + [2, 9, 10, 1])
        q = torch.tensor([2, 30+i, 42+i, 0, 1])
        rows.append(dict(doc_input_ids=ids, doc_attention_mask=torch.ones_like(ids),
                         doc_pixel_values=torch.randn(3,224,224),
                         query_input_ids=q, query_attention_mask=torch.ones_like(q)))
    return rows, lambda examples: {k: torch.stack([x[k] for x in examples]) for k in examples[0]}


def main(args):
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(argv=sys.argv, cwd=str(Path.cwd()), python=sys.executable, torch=torch.__version__,
                  source_commit="cae32d372ce8ce40363f50283d81760d1e301424", reload_atol=1e-5 if args.tiny else 1e-4,
                  reload_rtol=1e-5 if args.tiny else 1e-4, score_autocast="bf16" if args.device=="cuda" else "disabled")
    (out/"invocation.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    import shutil
    code_dir=out/'code';code_dir.mkdir()
    hashes={}
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source,code_dir/source.name)
        hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'code-sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    started = time.perf_counter()
    try:
        set_seed(20261116); torch.set_num_threads(4)
        device = args.device
        if device == "cuda": torch.cuda.reset_peak_memory_stats()
        processor = None
        if args.tiny:
            cfg = PaliGemmaConfig(
                vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=4, image_size=224, patch_size=14),
                text_config=dict(vocab_size=512, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=1, head_dim=8,
                                 pad_token_id=0, bos_token_id=2, eos_token_id=1),
                projection_dim=32, hidden_size=32, image_token_index=511, pad_token_id=0)
            base = ColPali(cfg)
            base.save_pretrained(out/"tiny-base")
            model = get_peft_model(base, LoraConfig(r=4,lora_alpha=4,lora_dropout=0.0,bias="none",
                target_modules=r"(.*language_model.*(q_proj|v_proj).*$|.*custom_text_proj.*$)"))
            dataset, collator = tiny_inputs(); patches=256; image_token=511
        else:
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            model = ColPali.from_pretrained(args.base, torch_dtype=dtype, local_files_only=True, attn_implementation="sdpa")
            model.load_adapter(args.adapter, is_trainable=True)
            processor = ColPaliProcessor.from_pretrained(args.adapter, local_files_only=True)
            from datasets import load_dataset
            from PIL import Image
            if str(args.data).endswith('.json'):
                manifest_path=Path(args.data)
                manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
                raw=[{**row,'image':Image.open(manifest_path.parent/row['image']).convert('RGB')} for row in manifest['rows']]
            else:
                raw = load_dataset("parquet", data_files=args.data, split="train", cache_dir=str(out/"dataset-cache"))
            # Correctness only: four distinct source pages, no scores/selection claims.
            seen=set(); selected=[]
            for i, row in enumerate(raw if isinstance(raw,list) else raw.select_columns(["source","image_filename","query"])):
                key=(row['source'],row['image_filename'])
                if key not in seen and row['query']:
                    seen.add(key); selected.append(i)
                if len(selected)==4: break
            if len(selected)!=4: raise ValueError("Need four distinct positive pages")
            dataset=[raw[i] for i in selected] if isinstance(raw,list) else raw.select(selected)
            collator=VisualRetrieverCollator(processor,max_length=50)
            (out/"sample-ids.json").write_text(json.dumps({"row_indices":selected,"purpose":"correctness only"},indent=2))
            patches=1024; image_token=model.config.image_token_index
        model.to(device)
        trainable_before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        if not trainable_before or any("lora_" not in n for n in trainable_before):
            raise RuntimeError("Unexpected trainable parameter scope")
        frozen_before=frozen_digest(model)
        callback=AuditCallback()
        tr_args=TrainingArguments(output_dir=str(out/"trainer"), max_steps=args.steps,
            per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=1,
            learning_rate=args.learning_rate, warmup_steps=0, weight_decay=0.0, lr_scheduler_type="constant",
            optim="adamw_torch", logging_steps=1, save_strategy="steps", save_steps=args.steps,
            save_total_limit=1, eval_strategy="no", report_to="none", remove_unused_columns=False,
            dataloader_num_workers=0, dataloader_drop_last=True, seed=20261116, data_seed=20261116,
            use_cpu=device=="cpu", bf16=device=="cuda", gradient_checkpointing=not args.tiny,
            gradient_checkpointing_kwargs={"use_reentrant":False}, disable_tqdm=True)
        klass=ContrastiveTrainer if args.mode=="upstream" else CompressionTrainer
        extras={} if args.mode=="upstream" else dict(image_token_id=image_token,
            k=args.k if args.mode=="compressed" else 0, expected_patches=patches,
            query_policy=args.query_policy)
        trainer=klass(model=model,args=tr_args,train_dataset=dataset,data_collator=collator,
                      loss_func=ColbertPairwiseCELoss(),is_vision_model=True,callbacks=[callback],**extras)
        result=trainer.train()
        if not __import__('math').isfinite(result.training_loss): raise RuntimeError("Nonfinite loss")
        changed={n:float((p.detach().cpu()-trainable_before[n]).abs().max())
                 for n,p in model.named_parameters() if p.requires_grad}
        if not any(v>0 for v in changed.values()): raise RuntimeError("No trainable parameter update")
        frozen_after=frozen_digest(model)
        if frozen_before != frozen_after: raise RuntimeError("Frozen parameter bytes changed")
        batch=collator([dataset[0],dataset[1]])
        batch={k:v.to(device) for k,v in batch.items()}
        def scores(m):
            m.eval()
            with torch.no_grad(), torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
                _,(q,d)=trainer.compute_loss(m,batch,return_outputs=True)
                return maxsim(q,d).detach().cpu(), list(d.shape)
        score_before, shape=scores(model)
        model.save_pretrained(out/"adapter")
        if processor is not None: processor.save_pretrained(out/"adapter")
        # Release Trainer references before loading a second 3B base.
        trainer.model=None; trainer.model_wrapped=None; trainer.optimizer=None;trainer.lr_scheduler=None
        trainer.accelerator.free_memory()
        del model; gc.collect()
        if device=="cuda": torch.cuda.empty_cache()
        if args.tiny:
            reloaded=PeftModel.from_pretrained(ColPali.from_pretrained(out/"tiny-base"),out/"adapter")
        else:
            reloaded=ColPali.from_pretrained(args.base,torch_dtype=torch.bfloat16 if device=="cuda" else torch.float32,
                                           local_files_only=True,attn_implementation="sdpa")
            reloaded.load_adapter(out/"adapter")
        reloaded.to(device)
        score_after,_=scores(reloaded)
        torch.testing.assert_close(score_before,score_after,atol=config['reload_atol'],rtol=config['reload_rtol'])
        report=dict(status="passed_tiny_upstream_architecture_only" if args.tiny else "passed_real_model_smoke",
            mode=args.mode,training_metrics=result.metrics,trainable_parameters=sum(x.numel() for x in trainable_before.values()),
            changed_tensors=sum(v>0 for v in changed.values()),parameter_max_updates=changed,
            frozen_sha256_before=frozen_before,frozen_sha256_after=frozen_after,gradients=callback.steps,
            page_shape=shape,reload_max_abs_error=float((score_before-score_after).abs().max()),
            fixed_scores_before=score_before.tolist(),fixed_scores_after=score_after.tolist(),
            wall_seconds=time.perf_counter()-started,
            cuda_peak_allocated=torch.cuda.max_memory_allocated() if device=="cuda" else None,
            cuda_peak_reserved=torch.cuda.max_memory_reserved() if device=="cuda" else None,
            pooling_seconds=trainer.pool.timings if args.mode=="compressed" else [],
            quality_evaluation=False)
        (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k not in ['gradients','parameter_max_updates','pooling_seconds']},indent=2))
    except Exception:
        (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        (out/'failure-resources.json').write_text(json.dumps(dict(wall_seconds=time.perf_counter()-started,
            cuda_peak_allocated=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
            gradient_steps=callback.steps if 'callback' in locals() else []),indent=2),encoding='utf-8')
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["upstream","matched-full","compressed"],required=True)
    p.add_argument("--output",required=True);p.add_argument("--tiny",action="store_true")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--steps",type=int,default=2)
    p.add_argument("--base",default=str(ROOT/"toolkit-repro/models/colpaligemma-3b-pt-448-base-30ab955d073de4a91dc5a288e8c97226647e3e5a"))
    p.add_argument("--adapter",default=str(ROOT/"toolkit-repro/models/colpali-v1.3-b5c6dd62125326e6f0b540c1f7b36e901cdc0a11"))
    p.add_argument("--k",type=int,default=128)
    p.add_argument("--query-policy",choices=["toolkit-id-ge4","attention-only"],default="toolkit-id-ge4")
    p.add_argument("--learning-rate",type=float,default=5e-5)
    p.add_argument("--data");main(p.parse_args())
