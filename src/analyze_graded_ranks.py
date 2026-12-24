"""Post-hoc accounting for the grade mix of retrieved pages and their order."""
import argparse
from collections import Counter
from math import fsum, log2
from pathlib import Path
import sys

from .encode_economics import save
from .evaluate_collection import judgments
from .utils.files import digest, load


def account(top, grades):
    def dcg(values):
        return fsum(g/log2(i+2) for i,g in enumerate(values))
    ideal = dcg(sorted(grades.values(),reverse=True)[:5])
    gains = [grades.get(page,0) for page in top]
    best = dcg(sorted(gains,reverse=True))/ideal
    gap = best - dcg(gains)/ideal
    if gap < -1e-12:
        raise ValueError("Invalid sorting loss")
    return dict(best=best, gap=gap, grade_one=gains.count(1), grade_two=gains.count(2),
                first_grade=gains[0])


def run(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    root = Path("runs/hr-retrieval")
    evidence = load("runs/hr-verification/audit.json")
    assert evidence["summary"]==digest(root/"summary.json")
    summary = load(root/"summary.json")
    ids = load("runs/source-competition/ids.json")
    qids = list(map(str,ids["queries"]))
    labels,_ = judgments("hr",ids["pages"],set(qids))
    report = {}
    for key,record in summary["methods"].items():
        file = root/(key+"-rankings.json")
        assert digest(file)==record["rankings_sha256"]
        saved = load(file)
        values = [account(saved[q]["top100"][:5],labels[q]) for q in qids]
        errors = [abs(r["best"]-r["gap"]-saved[q]["metrics"]["nDCG@5"]) for r,q in zip(values,qids)]
        assert max(errors)<1e-12
        report[key] = dict(best=fsum(r["best"] for r in values)/len(values),
                           gap=fsum(r["gap"] for r in values)/len(values),
                           grade_one=sum(r["grade_one"] for r in values),
                           grade_two=sum(r["grade_two"] for r in values),
                           first=Counter(r["first_grade"] for r in values))
    effects = {}
    for name,stats in summary["contrasts"].items():
        a,b = (report[n] for n in name.split("_minus_"))
        membership,ordering = a["best"]-b["best"], b["gap"]-a["gap"]
        assert abs(membership+ordering-stats["mean"])<1e-12
        effects[name] = dict(membership=membership,ordering=ordering)
    out.mkdir(exist_ok=False,parents=True)
    save(out/"decomposition.json",dict(command=sys.argv,source=digest(Path(__file__)),summary=evidence["summary"],
                                       methods=report,effects=effects))
    print(report,effects)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
