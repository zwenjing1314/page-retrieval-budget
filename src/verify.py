"""Verify model snapshots, data and saved Economics rankings."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from .dataset.development import inspect_shard
from .evaluation.economics import check_references
from .models import check_model_snapshots
from .utils.files import check_snapshot, digest, load


ROOT = Path(__file__).resolve().parents[1]


def main(out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    config = ROOT / "configs/verification.json"
    cfg = load(config)
    manifest = ROOT / cfg["reference_inputs"]
    paths = {key: ROOT / path for key, path in load(manifest).items()}
    paths["economics"] = ROOT / cfg["economics"]
    recipe = load(ROOT / cfg["model_initialization_from"])
    upstream = subprocess.check_output(
        ["git", "-C", ROOT / cfg["upstream"], "rev-parse", "HEAD"], text=True
    ).strip()
    assert upstream == recipe["source_commit"]
    out.mkdir(parents=True, exist_ok=False)
    snapshots = check_model_snapshots(ROOT, recipe["initialization"])
    snapshots["economics"] = check_snapshot(paths["economics"])
    assert cfg["economics"].endswith(snapshots["economics"]["revision"])
    audit = dict(command=sys.argv, upstream=upstream, config_sha256=digest(config),
                 inputs_sha256=digest(manifest), snapshots=snapshots,
                 development=inspect_shard(paths, ROOT), economics=check_references(paths, out))
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="New output directory name under runs")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("Use ASCII letters, digits, underscores or hyphens, starting with a letter or digit")
    main(ROOT / "runs" / args.run_name)
