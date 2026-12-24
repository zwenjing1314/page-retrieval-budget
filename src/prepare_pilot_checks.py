"""Collect paired evidence pages for a separate, unblinded follow-up inspection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from hashlib import sha256

import pyarrow.parquet as pq

from .audit_pilot_pixels import save
from .utils.files import load,digest


def load_pilot():
    reading = Path("runs/pilot-reading")
    for k,v in load(reading/"lock.json").items():
        assert digest(Path(k))==v
    pixels = Path("runs/pilot-pixels")
    for k,v in load(pixels/"summary.json")["hashes"].items():
        assert digest(Path(k))==v
    keys = Path("runs/roles-pilot/private/key.json")
    assert digest(keys)==load("runs/roles-pilot/manifest.json")["hashes"][str(keys)]
    original = load(keys)
    file = Path("data/raw/MMDocIR/MMDocIR_Train_Dataset/annotations_top1_negative/MP-DocVQA_train.jsonl")
    assert digest(file)==load("runs/mmdocir-image-intake/summary.json")["annotation_sha256"]
    with file.open(encoding="utf8") as f:
        questions = {item["query_id"]:item for item in map(json.loads,f)}
    forms = load("runs/mmdocir-image-intake/blind/forms.json")
    pages = load(pixels/"pages.json")
    ids = {(p["doc"],p["page"]):i for i,p in enumerate(pages)}
    def index(passage):
        return ids[passage["doc_name"],passage["page_id"]]
    rows = []
    for mark,question in zip(load(reading/"reading.json")["items"],forms,strict=True):
        assert (question["card"],question["image_ref"])==(mark["card"],mark["image_ref"])
        ref = original[mark["image_ref"]]
        item = ref["items"][mark["card"]]
        r = questions[item["query_id"]]
        assert r["query"]==question["question"]
        pos = index(r["positive_passages"][0])
        neg = index(r["negative_passages"][0])
        target = ids[ref["doc"],int(ref["page"])]
        assert target==(pos if item["recorded_role"]=="positive" else neg)
        file_hashes = load("runs/mmdocir-image-intake/summary.json")["pilot_hashes"]
        assert pages[target]["image"]==next(v for k,v in file_hashes.items() if k.startswith(mark["image_ref"]+"."))
        distance = (int(pages[pos]["phash"],16)^int(pages[neg]["phash"],16)).bit_count()
        rows.append(dict(**mark,**item,pos=pos,neg=neg,target=target,component=ref["component"],
                     distance=distance,same=pages[pos]["rgb"]==pages[neg]["rgb"]))
    assert len(rows)==199 and len({r["component"] for r in rows})==30
    return rows,pages


def accepted(r):
    return ((r["recorded_role"]=="positive" and r["judgment"]=="answerable") or
            (r["recorded_role"]=="mined" and r["judgment"]=="absent"))


def collect(output):
    rows,pages = load_pilot()
    config = load("configs/pilot_direction.json")
    threshold = config["phash_limit"]
    refs = defaultdict(list)
    families = defaultdict(lambda:defaultdict(set))
    for r in rows:
        if accepted(r) and r["distance"]>threshold:
            families[r["image_ref"]][r["recorded_role"]].add(r["family"])
    eligible = {name for name,by_role in families.items() if len(by_role)==2 and
                min(map(len,by_role.values()))>=config["min_groups_per_role"] and
                not by_role["positive"].intersection(by_role["mined"])}
    for r in rows:
        if (r["image_ref"] in eligible and accepted(r)) or r["distance"]<=threshold:
            other = r["neg"] if r["pos"]==r["target"] else r["pos"]
            refs[other].append(r["card"])
    targets = {r["target"]:r["image_ref"] for r in rows}
    for i,j,d,same in load("runs/pilot-pixels/neighbors.json"):
        for a,b in [(i,j),(j,i)]:
            if a in targets:
                refs[b].append(targets[a])
    path = Path("data/raw/MMDocIR/MMDocIR_Train_Dataset/parquet/MP-DocVQA_filter.parquet")
    assert digest(path)==load("runs/pilot-pixels/summary.json")["parquet_sha256"]
    output.mkdir(parents=True,exist_ok=False)
    file = pq.ParquetFile(path,memory_map=True,pre_buffer=False)
    offset = 0
    records = []
    for batch in file.iter_batches(batch_size=32,columns=["image"],use_threads=False):
        for i in range(offset,offset+len(batch)):
            if i in refs:
                b = batch.column(0)[i-offset].as_py()
                assert sha256(b).hexdigest()==pages[i]["image"]
                name = f"check_{len(records):03d}"+(".png" if b.startswith(b"\x89PNG") else ".jpg")
                with (output/name).open("xb") as f:
                    f.write(b)
                records.append(dict(name=name,idx=i,refs=refs[i],sha256=pages[i]["image"]))
        offset += len(batch)
    assert len(records)==len(refs)
    save(output/"mapping.json",dict(eligible=sorted(eligible),files=records,
         source=digest(Path(__file__)),reading=digest(Path("runs/pilot-reading/lock.json"))))
    print(sorted(eligible),len(records))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    collect(parser.parse_args().output)
