"""Bounded CPU correctness checks; never equivalent to v1.3 training acceptance."""
import json
from pathlib import Path
import sys
import time
import torch
import numpy as np
from compression import WardPool, exact_k_labels, maxsim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/upstream/colpali"))
from colpali_engine.loss.late_interaction_losses import ColbertPairwiseCELoss


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261116)
    torch.set_num_threads(4)
    start = time.perf_counter()
    x = torch.randn(1024, 128, requires_grad=True)
    pool = WardPool(128)
    z = pool(x)
    # Compare against independently accumulated means under fixed labels.
    from scipy.cluster.hierarchy import linkage
    normalized = torch.nn.functional.normalize(x.float(), dim=-1)
    labels = exact_k_labels(linkage(normalized.detach().double().numpy(), method="ward"), 1024, 128)
    direct = torch.stack([normalized[labels == i].mean(0) for i in range(128)])
    direct = torch.nn.functional.normalize(direct, dim=-1)
    torch.testing.assert_close(z, direct, rtol=1e-5, atol=1e-6)
    q = torch.randn(2, 7, 128, requires_grad=True)
    docs = torch.stack([z, pool(torch.randn_like(x))])
    loss = ColbertPairwiseCELoss()(q, docs)
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    # Antipodal matches must stay negative; no fake zero page slots.
    negative_score = maxsim(torch.tensor([[[1., 0.]]]), torch.tensor([[[-1., 0.]]])).item()
    assert negative_score == -1
    for bad, k in [(torch.zeros(4, 2), 2), (torch.ones(4, 2), 5)]:
        try: WardPool(k)(bad)
        except ValueError: pass
        else: raise AssertionError("Invalid input accepted")
    duplicate = WardPool(3)(torch.ones(8, 4))
    assert duplicate.shape == (3, 4)
    # Exact K=1, K=N, and duplicate/tied observations.
    assert WardPool(1)(torch.rand(8, 4)).shape == (1, 4)
    identity = torch.rand(8, 4)
    torch.testing.assert_close(WardPool(8)(identity), torch.nn.functional.normalize(identity, dim=-1))
    stored = z.detach().half().numpy()
    stored.tofile(out / "page.fp16")
    assert (out / "page.fp16").stat().st_size == 32768
    report = dict(status="passed_component_checks_only", seed=20261116,
                  shape=list(z.shape), finite_loss=loss.item(), input_gradient_l1=x.grad.abs().sum().item(),
                  mean_max_error=(z-direct).abs().max().item(), raw_vector_bytes=stored.nbytes,
                  linkage_transfer_seconds=pool.timings, wall_seconds=time.perf_counter()-start,
                  checks=["live gradients", "independent member means", "negative MaxSim", "zero rejection", "invalid K rejection", "exact K on ties", "K=1", "K=N", "actual FP16 file size"])
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
