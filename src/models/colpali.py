"""Verify local ColPali assets and select projected tokens before pooling."""

from ..utils.files import check_snapshot


def check_model_snapshots(root, initialization):
    snapshots = {}
    for name in ("base", "adapter"):
        snapshot = check_snapshot(root / initialization[name + "_path"])
        if (snapshot["revision"] != initialization[name + "_revision"]
                or snapshot["repo"] != initialization[name + "_id"]):
            raise ValueError(f"Unexpected ColPali {name} snapshot")
        snapshots[name] = snapshot
    return snapshots


def page_tokens(outputs, input_ids, attention_mask, image_token_id, expected_patches=1024):
    """Return valid visual tokens as [pages, patches, dimension] in input order."""
    if outputs.ndim != 3 or outputs.shape[:2] != input_ids.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("Page IDs and attention masks must match the output batch and length")
    visual = (input_ids == image_token_id) & attention_mask.bool()
    if expected_patches < 1 or not (visual.sum(dim=1) == expected_patches).all():
        raise ValueError(f"Expected {expected_patches} valid visual tokens per page")
    return outputs[visual].reshape(len(outputs), expected_patches, outputs.shape[-1]).float()


def query_tokens(outputs, attention_mask):
    """Select the attended tokens of one query, including attended special tokens."""
    if outputs.ndim != 2 or attention_mask.shape != outputs.shape[:1] or not attention_mask.any():
        raise ValueError("Expected a single query with at least one attended token")
    return outputs[attention_mask.bool()].float()
