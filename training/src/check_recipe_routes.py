"""Check the new paired representation/loss routes with synthetic outputs, no training."""
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/upstream/colpali"))
from colpali_engine.loss.late_interaction_losses import ColbertPairwiseCELoss
from compression import WardPool, select_query_tokens
from trainer import CompressionTrainer


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261116)
    inputs = dict(query_input_ids=torch.tensor([[2, 10, 0, 0], [2, 11, 0, 0]]),
                  query_attention_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]]),
                  doc_input_ids=torch.tensor([[7, 99, 99, 99, 99, 0]] * 2),
                  doc_attention_mask=torch.tensor([[1, 1, 1, 1, 1, 0]] * 2),
                  doc_pixel_values=torch.zeros(2, 3, 2, 2))
    query = torch.nn.functional.normalize(torch.randn(2, 4, 8), dim=-1)
    pages = torch.nn.functional.normalize(torch.randn(2, 6, 8), dim=-1)
    class OutputsOnly:
        def __call__(self, **kwargs):
            return pages if "pixel_values" in kwargs else query
    def route(k):
        # Bypass Trainer initialization deliberately: only representation/loss logic is under test.
        trainer = object.__new__(CompressionTrainer)
        trainer.pool = WardPool(k) if k else None
        trainer.query_policy = "attention-only"
        trainer.image_token_id = 99
        trainer.expected_patches = 4
        trainer.loss_func = ColbertPairwiseCELoss()
        return trainer
    full = route(0)
    compressed = route(2)
    full_loss, (full_q, full_d) = full.compute_loss(OutputsOnly(), inputs, return_outputs=True)
    compressed_loss, (compressed_q, compressed_d) = compressed.compute_loss(OutputsOnly(), inputs, return_outputs=True)
    torch.testing.assert_close(full_q, compressed_q)
    torch.testing.assert_close(full_d, pages[:, 1:5])
    assert full_d.shape == (2, 4, 8) and compressed_d.shape == (2, 2, 8)
    assert torch.count_nonzero(full_q[:, 2]) > 0 and torch.count_nonzero(full_q[:, 3]) == 0
    legacy = select_query_tokens(query, inputs)
    assert torch.count_nonzero(legacy[:, [0, 2, 3]]) == 0
    torch.testing.assert_close(legacy[:, 1], query[:, 1])
    torch.testing.assert_close(full_loss, ColbertPairwiseCELoss()(full_q, full_d))
    torch.testing.assert_close(compressed_loss, ColbertPairwiseCELoss()(compressed_q, compressed_d))
    errors = []
    for label, bad_inputs in [
        ("single-positive-batch", {k: v[:1] for k, v in inputs.items()}),
        ("explicit-negative-not-supported", {**inputs, "neg_doc_input_ids": inputs["doc_input_ids"]}),
    ]:
        try:
            compressed.compute_loss(OutputsOnly(), bad_inputs)
        except (ValueError, NotImplementedError):
            errors.append(label)
        else:
            raise AssertionError(label)
    report = dict(status="passed_synthetic_routes_only", training_started=False,
                  checks=["matched query representation", "full patch selection", "compressed capacity",
                          "valid augmentation retained", "padding excluded", "legacy default preserved",
                          "upstream loss reused", *errors],
                  full_loss=float(full_loss), compressed_loss=float(compressed_loss),
                  limitation="No Trainer initialization, encoder forward, optimizer step or reload tested")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
