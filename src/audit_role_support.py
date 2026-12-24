"""Audit repeated roles and error support in existing reports. No candidate selection."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from .utils.files import digest, load


def role_counts(pages):
    positives = sum(p["positive_groups"] >= 2 for p in pages)
    if any(p["other_hard_groups"] is None for p in pages):
        return dict(repeated_positive=positives, dual=None, dual2=None, same_dual2=None)
    def count(field, threshold):
        return sum(min(p["positive_groups"], p[field]) >= threshold for p in pages)
    return dict(repeated_positive=positives, dual=count("other_hard_groups", 1),
                dual2=count("other_hard_groups", 2), same_dual2=count("same_source_hard_groups", 2))


def coefficient_check(pos, neg):
    """Uniform per page, uniform per intent within each side, aligned intent rows."""
    p, n = pos.sum(0), neg.sum(0)
    keep = (p > 0) & (n > 0)
    if not keep.any():
        return None
    coeff = (pos[:, keep] / p[keep] - neg[:, keep] / n[keep]) / keep.sum()
    assert np.max(np.abs(coeff.sum(0))) < 1e-12
    imbalance = coeff.sum(1)
    return dict(pages=int(keep.sum()), nonzero_rows=int((abs(imbalance) > 1e-12).sum()),
                total_rows=len(imbalance), max_abs_row=float(abs(imbalance).max()),
                row_l1=float(abs(imbalance).sum()))


def support(full, ward, truth, group, eps, pages):
    """Fixed full top-five positives vs unmarked ranks 6..10, without extra filtering."""
    rows = np.arange(len(truth))[:, None]
    rank = np.argsort(-full, kind="stable")
    left = rank[:, :5].repeat(5, axis=1)
    right = np.tile(rank[:, 5:10], (1, 5))
    valid = truth[rows, left] & ~truth[rows, right]
    gap = ward[rows, left] - ward[rows, right]
    error = valid & (gap < -eps)
    _, group = np.unique(group, return_inverse=True)
    masks = []
    for page_ids in (left, right):
        i, j = np.where(valid)
        active = np.zeros((group.max()+1, len(pages)), dtype=bool)
        active[group[i], page_ids[i, j]] = True
        masks.append(active)
    labelled = np.zeros_like(masks[0])
    np.logical_or.at(labelled, group, truth)
    assert [int(v) for v in labelled.sum(0)] == [p["positive_groups"] for p in pages]
    pos, neg = masks[0], masks[1] & ~labelled
    i, j = np.where(error)
    failed = np.zeros_like(pos)
    failed[group[i], left[i, j]] = True
    repeated = failed.sum(0) >= 2
    dual = (pos.sum(0) > 0) & (neg.sum(0) > 0)
    dual2 = (pos.sum(0) >= 2) & (neg.sum(0) >= 2)
    strict = np.array([min(p["positive_groups"], p["same_source_hard_groups"]) >= 2
                       for p in pages])
    outside = np.argsort(np.argsort(-ward, kind="stable"), axis=1) >= 5
    per_page = []
    for k, page in enumerate(pages):
        err = i[left[i, j] == k]
        per_page.append(dict(page=page["page"], source=page["source"],
                             positive_groups=int(pos[:, k].sum()),
                             competitor_groups=int(neg[:, k].sum()),
                             error_groups=np.where(failed[:, k])[0].tolist(),
                             error_query_rows=sorted(set(err.tolist())), error_pairs=len(err)))
    return dict(pairs=int(valid.sum()), errors=len(i), queries=len(set(i)), groups=len(set(group[i])),
                error_positive_pages=int(failed.any(0).sum()), error_positive_documents=len(
                    {r["source"] for r in per_page if r["error_pairs"]}),
                unique_query_positive_pairs=len(set(zip(i, left[i, j]))),
                unique_group_positive_pairs=int(failed.sum()), repeated_error_pages=int(repeated.sum()),
                errors_on_repeated_error_pages=int(repeated[left[i, j]].sum()),
                errors_positive_outside_five=int(outside[i, left[i, j]].sum()),
                errors_with_strict_top_ten_support=int(strict[left[i, j]].sum()),
                error_pages_with_strict_top_ten_support=int((strict & failed.any(0)).sum()),
                boundary_dual=int(dual.sum()), boundary_dual2=int(dual2.sum()),
                boundary_dual2_error_pages=int((dual2 & failed.any(0)).sum()),
                boundary_group_conflicts=int((labelled & masks[1]).sum()),
                linear=coefficient_check(pos, neg), per_page=per_page)


def run(out):
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    files = {}

    def record(path):
        files[str(path)] = digest(path)
        return path

    cfg = load(record(Path("configs/representative_scope.json")))
    root = Path("runs")
    result = {}
    for name in ("calibration", "development", "vidore_v3_hr", "economics", "shiftproject_test"):
        data = load(record(root / "role-coverage" / (name + ".json")))
        pages = data["pages"]
        totals = role_counts(pages)
        counts = data["summary"].get("competitors", {}).get("10", {})
        for key in ("dual", "dual2"):
            assert totals[key] == counts.get(key)
        by_doc = {doc: role_counts([p for p in pages if p["source"] == doc])
                  for doc in sorted({p["source"] for p in pages})}
        result[name] = dict(**totals, documents=by_doc)
        if name not in ("economics", "shiftproject_test"):
            continue
        short, folder = (("economics", "economics-fixed-128") if name == "economics"
                         else ("shift", "shift-retrieval"))
        assert [p["page"] for p in pages] == list(range(len(pages)))
        cache = root / "angular-diagnostics" / short
        with np.load(record(cache / "scores.npz"), allow_pickle=False) as z:
            full, ward, truth, group, keys = (z[k] for k in ("full", "ward128", "truth", "group", "keys"))
        assert np.isfinite(full).all() and np.isfinite(ward).all()
        assert full.shape == ward.shape == truth.shape == (len(keys), len(pages))
        assert truth.dtype == bool and len(set(keys)) == len(keys)
        methods = load(record(root / folder / "summary.json"))["methods"]
        for label, scores in (("full", full), ("ward128", ward)):
            path = record(root / folder / (label + "-rankings.json"))
            assert files[str(path)] == methods[label]["rankings_sha256"]
            frozen = load(path)
            assert set(frozen) == set(keys)
            expected = [frozen[q]["top100"] for q in keys]
            np.testing.assert_array_equal(np.argsort(-scores, kind="stable")[:, :100], expected)
        idx = root / folder / "ward128"
        assert {f.name: f.stat().st_size for f in idx.iterdir()} == methods["ward128"]["files"]
        result[name]["ward_index_bytes"] = sum(methods["ward128"]["files"].values())
        stats = support(full, ward, truth, group, cfg["precision_tolerance"], pages)
        frozen = load(record(cache / "summary.json"))
        assert (stats["pairs"], stats["errors"], stats["queries"]) == (
            frozen["valid"], frozen["wrong"], frozen["wrong_queries"])
        result[name]["boundary"] = stats
    out.mkdir(exist_ok=False, parents=True)
    for name, data in result.items():
        if "boundary" in data:
            rows = data["boundary"].pop("per_page")
            with (out / (name + ".json")).open("x", encoding="utf8") as stream:
                json.dump(rows, stream, indent=2, ensure_ascii=False)
    with (out / "summary.json").open("x", encoding="utf8") as stream:
        json.dump(dict(inputs=files, source=digest(Path(__file__)), numpy=np.__version__,
                       python=sys.version, command=sys.argv, datasets=result),
                  stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
