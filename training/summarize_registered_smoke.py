"""Build a source-bound acceptance report for the three registered real-model runs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import math

from execute_registered_smoke import ROOT, BUNDLE, ORDER, acceptance


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    output = BUNDLE / "real-validation-summary.json"
    if output.exists():
        raise FileExistsError("Preserve the existing acceptance summary")
    summary = dict(status="passed_registered_local_engineering_validation",
                   created_utc=datetime.now(timezone.utc).isoformat(),
                   strict_light_colpali_reproduction=False, formal_training_launch_ready=False,
                   paid_resources_used=False, quality_evaluation=False, runs=[], evidence_sha256={})
    names = {"upstream": "原上游训练路径（含提示token）",
             "matched-full": "匹配完整1024patch＋MaxSim",
             "compressed": "原embedding Euclidean Ward256＋MaxSim"}
    invocations = {}
    samples = {}
    for mode in ORDER:
        result = acceptance(mode)
        run = BUNDLE / f"{mode}-real"
        process = BUNDLE / f"{mode}-process"
        report = read(run / "report.json")
        record = read(process / "process.json")
        invocation = read(run / "invocation.json")
        invocations[mode] = invocation
        samples[mode] = read(run / "sample-ids.json")
        state = read(run / "trainer/checkpoint-2/trainer_state.json")
        assert state["global_step"] == 2
        assert invocation["learning_rate"] == 5e-4 and invocation["query_policy"] == "attention-only"
        assert invocation["k"] == 256 and not invocation["tiny"]
        assert all(math.isfinite(v) and v > 0 for v in report["parameter_max_updates"].values())
        for step in report["gradients"]:
            assert all(math.isfinite(v) and v > 0 for v in step["gradient_norms"].values())
        # Core executable sources match preflight and each run's archived code copy.
        snapshot = read(run / "code-sha256.json")
        for name in ["smoke_train.py", "compression.py", "trainer.py"]:
            assert hashlib.sha256((ROOT / "training/src" / name).read_bytes()).hexdigest() == snapshot[name]
        result.update(name=names[mode], optimizer_steps=state["global_step"],
                      trainable_parameters=report["trainable_parameters"],
                      step_losses=[row["loss"] for row in state["log_history"] if "loss" in row],
                      mean_training_loss=report["training_metrics"]["train_loss"],
                      trainer_runtime_seconds=report["training_metrics"]["train_runtime"],
                      cuda_peak_allocated_bytes=report["cuda_peak_allocated"],
                      cuda_peak_reserved_bytes=report["cuda_peak_reserved"],
                      peak_sampled_process_tree_rss_bytes=max(s["rss_bytes"] or 0 for s in record["resource_samples"]),
                      pooling_calls=len(report["pooling_seconds"]),
                      pooling_total_seconds=sum(report["pooling_seconds"]),
                      frozen_sha256=report["frozen_sha256_before"],
                      adapter_file_bytes=(run / "adapter/adapter_model.safetensors").stat().st_size)
        summary["runs"].append(result)
        for path in [run / "report.json", run / "invocation.json", run / "code-sha256.json",
                     run / "sample-ids.json", process / "process.json", BUNDLE / f"{mode}-execution.json",
                     run / "trainer/checkpoint-2/trainer_state.json", run / "adapter/adapter_model.safetensors"]:
            summary["evidence_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert samples["upstream"] == samples["matched-full"] == samples["compressed"]
    assert len({row["frozen_sha256"] for row in summary["runs"]}) == 1
    def shared(invocation):
        return {k: v for k, v in invocation.items() if k not in {"mode", "output", "argv"}}
    assert shared(invocations["matched-full"]) == shared(invocations["compressed"])
    summary["matched_settings_except_mode_and_output"] = True
    summary["same_selected_fixture_rows"] = True
    export = ROOT / "training/runs/ward256-index-export-20261116-01"
    exported = read(export / "report.json")
    export_process = read(ROOT / "training/runs/ward256-index-export-process-20261116-01/process.json")
    assert export_process["exit_code"] == 0 and not export_process["timeout"]
    assert exported["k"] == 256 and exported["query_policy"] == "attention-only"
    assert exported["raw_vector_bytes"] == 4 * 256 * 128 * 2
    for name, digest in exported["files_sha256"].items():
        assert hashlib.sha256((export / name).read_bytes()).hexdigest() == digest
        assert (export / name).stat().st_size == exported["index_file_bytes"][name]
    summary["flat_index"] = {k: exported[k] for k in ["raw_vector_bytes", "bytes_per_page", "index_file_bytes", "total_flat_index_file_bytes", "files_sha256"]}
    summary["flat_index"]["pages"] = 4
    summary["limits"] = [
        "Four viewer fixture pages and two optimizer steps: correctness only, not a retrieval-quality baseline",
        "Windows PyTorch peak allocated exceeds physical 12 GiB; not evidence of pure GPU-resident fitting",
        "Fixed two-page eval reload check does not verify optimizer/RNG resume trajectory or bitwise generalization",
        "Ward256/v1.3 continuation/token rules are explicit project adaptations, not verified author recipe",
        "Formal original-image manifests, document grouping, actual negative pool, checkpoint selection and evaluation pending",
        "Linux installation and target-device capacity unverified",
        "Index counts logical lengths of three necessary flat files, not database or filesystem allocated size"
    ]
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "evidence_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
