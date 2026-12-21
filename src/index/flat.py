"""Verify the page order, shape, byte count and digest of a frozen flat index."""
from ..utils.files import digest, load


def check_index(folder, ids, k, report, expected_hash):
    assert load(folder / "ids.json") == ids
    layout = dict(shape=[len(ids), k, 128], dtype="float16", order="C")
    assert load(folder / "layout.json") == layout
    sizes = {f.name: f.stat().st_size for f in folder.iterdir() if f.is_file()}
    assert sizes == report["index_files"]
    assert sizes["pages.fp16"] == len(ids) * k * 128 * 2
    assert sum(sizes.values()) == report["index_bytes"]
    assert digest(folder / "pages.fp16") == expected_hash
    return sizes
