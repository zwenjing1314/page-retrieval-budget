"""Read local evidence and verify model or dataset snapshots."""
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        if algorithm == "git-blob-sha1":
            prefix = f"blob {path.stat().st_size}\0".encode()
            return hashlib.file_digest(stream, lambda: hashlib.sha1(prefix)).hexdigest()
        return hashlib.file_digest(stream, algorithm).hexdigest()


def check_snapshot(folder):
    manifest = load(folder / "download-manifest.json")
    for item in manifest["files"]:
        path = folder / item["path"]
        assert path.stat().st_size == item["bytes"], path
        actual = digest(path, item.get("hash_algorithm", "sha256"))
        assert actual == item.get("sha256", item.get("hash")), path
    return dict(repo=manifest["repo"], revision=manifest["revision"], checked=len(manifest["files"]))
