from colpali_engine.trainer.contrastive_trainer import ContrastiveTrainer
import torch
from compression import WardPool, select_query_tokens, page_representations


class CompressionTrainer(ContrastiveTrainer):
    """Only adapts post-projector representations; upstream pairwise loss reused."""
    def __init__(self, *args, image_token_id, k=128, expected_patches=1024,
                 query_policy="toolkit-id-ge4", **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = WardPool(k) if k else None
        self.image_token_id = image_token_id
        self.expected_patches = expected_patches
        self.query_policy = query_policy

    def representations(self, model, inputs):
        if "neg_doc_input_ids" in inputs:
            raise NotImplementedError("This registered path uses in-batch negatives only")
        queries = model(input_ids=inputs["query_input_ids"], attention_mask=inputs["query_attention_mask"])
        docs = model(**{key[4:]: value for key, value in inputs.items() if key.startswith("doc_")})
        return select_query_tokens(queries, inputs, self.query_policy), page_representations(
            docs, inputs, self.image_token_id, self.pool, self.expected_patches)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if inputs["query_input_ids"].shape[0] < 2:
            raise ValueError("Pairwise in-batch loss requires at least two distinct pages")
        queries, docs = self.representations(model, inputs)
        loss = self.loss_func(queries, docs)
        return (loss, (queries, docs)) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=True):
        if not prediction_loss_only:
            raise ValueError("Only loss evaluation supported here; retrieval evaluation is separate")
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            return self.compute_loss(model, inputs).detach(), None, None
