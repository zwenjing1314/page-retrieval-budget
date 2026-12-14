"""Execute one already prepared stage-one command, with sequential acceptance gates."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "training/runs/recipe-preflight-20261116-01"
ORDER = ["upstream", "matched-full", "compressed"]


def acceptance(mode):
    report = json.loads((BUNDLE / f"{mode}-real/report.json").read_text())
    process = json.loads((BUNDLE / f"{mode}-process/process.json").read_text())
    expected = {"upstream": 1031, "matched-full": 1024, "compressed": 256}[mode]
    assert process["exit_code"] == 0 and not process["timeout"]
    assert report["status"] == "passed_real_model_smoke"
    assert report["page_shape"] == [2, expected, 128]
    assert report["frozen_sha256_before"] == report["frozen_sha256_after"]
    assert report["trainable_parameters"] == 39292928
    assert report["changed_tensors"] == 254
    assert len(report["gradients"]) == 2
    assert all(g["nonzero_gradient_tensors"] == 254 for g in report["gradients"])
    # The script has already checked the registered absolute/relative score tolerance.
    assert report["quality_evaluation"] is False
    return dict(status="passed_registered_smoke_acceptance", mode=mode,
                page_shape=report["page_shape"], changed_tensors=report["changed_tensors"],
                reload_max_abs_error=report["reload_max_abs_error"],
                wall_seconds=process["wall_seconds"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=ORDER)
    args = p.parse_args()
    receipt_path = BUNDLE / f"{args.mode}-execution.json"
    if receipt_path.exists():
        raise FileExistsError("Execution receipt already exists; do not silently retry")
    preflight = json.loads((BUNDLE / "report.json").read_text())
    for path, digest in preflight["source_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    sys.path.insert(0, str(ROOT / "training/src"))
    from prepare_light_recipe import validate
    validate(json.loads((BUNDLE / "recipe.json").read_text(encoding="utf-8")))
    for previous in ORDER[:ORDER.index(args.mode)]:
        acceptance(previous)
    commands_path = BUNDLE / "commands-not-executed.json"
    commands = json.loads(commands_path.read_text())
    item = next(x for x in commands if x["variant"] == args.mode)
    assert Path(item["cwd"]).resolve() == ROOT
    for suffix in ["real", "process"]:
        if (BUNDLE / f"{args.mode}-{suffix}").exists():
            raise FileExistsError("Registered output directory already exists")
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), status="running",
                   command=item["argv"], cwd=item["cwd"],
                   registered_commands_sha256=hashlib.sha256(commands_path.read_bytes()).hexdigest(),
                   launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   gpu_before=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv"], text=True))
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    try:
        completed = subprocess.run(item["argv"], cwd=item["cwd"], check=False)
        receipt["exit_code"] = completed.returncode
        if completed.returncode:
            raise RuntimeError(f"Registered smoke failed: {completed.returncode}")
        receipt["acceptance"] = acceptance(args.mode)
        receipt["status"] = "passed"
    except BaseException as exc:
        receipt["status"] = "failed"
        receipt["error"] = repr(exc)
        raise
    finally:
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt["acceptance"], indent=2))


if __name__ == "__main__":
    main()
