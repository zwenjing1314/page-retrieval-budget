"""Draw a document-component pilot for a future blinded evidence audit. No image access."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

from .audit_training_roles import key
from .utils.files import digest, load


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)


def prepare(output, screen, isolation, raw, seed, size):
    name = "MP-DocVQA_train"
    graph = load(isolation)
    assert raw.stem == name and digest(raw)==graph["inputs"][name]
    stats = load(screen/"summary.json")
    assert digest(isolation) == stats["hashes"][str(isolation)]
    data = load(screen/(name+".json"))
    group = {doc:i for i,members in enumerate(graph["with_text_and_name_alerts"]["groups"])
             for source,doc in members if source==name}
    support = {}
    for scenario, pages in data["scenario_pages"].items():
        counts = defaultdict(int)
        for doc,page in pages:
            counts[group[doc]] += 1
        support[scenario] = dict(groups=len(counts), peak=max(counts.values(),default=0))
    pool = defaultdict(list)
    allowed = set(map(tuple,data["scenario_pages"]["exclude_mixed_components"]))
    for page in data["review"]:
        if (page["doc"],page["page"]) in allowed:
            pool[group[page["doc"]]].append(page)
    assert sum(map(len,pool.values())) == len(allowed)
    with raw.open(encoding="utf-8-sig") as f:
        rows = {row["query_id"]:row for row in map(json.loads,filter(str.strip,f))}
    rng = random.Random(seed)
    selected = rng.sample(sorted(pool),size)
    mapping, cards = {}, []
    for number,component in enumerate(selected,1):
        entry = rng.choice(pool[component])
        d,p = entry["doc"],entry["page"]
        alias = f"page_{number:03d}"
        mapping[alias] = dict(component=component,doc=d,page=p,items={})
        for i in entry["ids"]:
            q = rows[i]
            pos,neg = [key(q[side][0])==(d,p) for side in ("positive_passages","negative_passages")]
            assert pos!=neg
            cards.append((alias,i,q["query"],"positive" if pos else "mined"))
    rng.shuffle(cards)
    review = []
    for number,(alias,i,text,label) in enumerate(cards,1):
        card = f"item_{number:04d}"
        mapping[alias]["items"][card] = dict(query_id=i,recorded_role=label)
        review.append(dict(card=card,image_ref=alias,question=text,judgment=None,
                           evidence=None,intent_group=None,uncertain_reason=None))
    assert len({v["doc"] for v in mapping.values()})==len(mapping)==size
    assert all(len(v["items"])>=4 for v in mapping.values())
    output.mkdir(parents=True,exist_ok=False)
    (output/"blind").mkdir()
    (output/"private").mkdir()
    write(output/"private/key.json",mapping)
    write(output/"blind/forms.json",review)
    files = [Path(__file__),screen/"summary.json",screen/(name+".json"),isolation,raw,
             output/"private/key.json",output/"blind/forms.json"]
    write(output/"manifest.json",dict(command=sys.argv,python=sys.version,seed=seed,draw=size,
          population_groups=len(pool),population_pages=len(allowed),support=support,
          items=len(review),images_verified=False,judgments=0,
          hashes={str(f):digest(f) for f in files}))
    print(len(pool),size,len(review),support)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("output","screen","isolation","raw"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--size",type=int,required=True)
    prepare(**vars(parser.parse_args()))
