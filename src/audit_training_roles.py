"""Offline metadata check for page-level MMDocIR JSONL annotations. No images required."""
from collections import defaultdict,Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import unicodedata

from .utils.files import digest
from .encode_economics import save


def key(row):
    doc=str(row["doc_name"]).strip()
    page=str(row["page_id"]).strip()
    if not doc or not page or None in (row["doc_name"],row["page_id"]):
        raise ValueError("Missing page identity")
    return doc,page


def audit(rows):
    positive,negative,same=defaultdict(set),defaultdict(set),defaultdict(set)
    text_docs=defaultdict(set)
    documents=defaultdict(set)
    all_pages=set()
    n=conflicts=empty=multi=missing=0
    for r in rows:
        n+=1
        text=" ".join(unicodedata.normalize("NFKC",r["query"]).casefold().split())
        if not text:
            raise ValueError("Empty question")
        q=sha256(text.encode()).hexdigest()
        pos={key(p) for p in r["positive_passages"]}
        neg={key(p) for p in r["negative_passages"]}
        if not pos:
            empty+=1
            continue
        missing+=not neg
        conflicts+=len(pos&neg)
        multi+=len(pos)>1
        ds={p[0] for p in pos}
        for d in ds:
            documents[d].add(q)
        text_docs[q].update(ds)
        all_pages.update(pos|neg)
        for p in pos:
            positive[p].add(q)
        for p in neg-pos:
            negative[p].add(q)
            if p[0] in ds:
                same[p].add(q)
    def count(bank,k):
        return sum(len(t)>=k and len(bank.get(p,set())-t)>=k for p,t in positive.items())
    summary=dict(rows=n,positive_documents=len(documents),mentioned_pages=len(all_pages),
                 positive_pages=len(positive),normalized_questions=len(text_docs),
                 repeated_text_across_documents=sum(len(v)>1 for v in text_docs.values()),
                 no_positive=empty,no_negative=missing,overlap_in_row=conflicts,multiple_positive=multi,
                 ambiguous_across_rows=sum(len(negative.get(p,set())&v) for p,v in positive.items()),
                 dual=count(negative,1),same_document_dual=count(same,1),dual_two=count(negative,2),
                 questions_per_positive_document=Counter(len(v) for v in documents.values()),
                 questions_per_positive_page=Counter(len(v) for v in positive.values()))
    per_page=[dict(doc=d,page=i,positive_texts=len(positive[d,i]),
                   distinct_negative_texts=len(negative[d,i]-positive[d,i]),
                   same_document_negative_texts=len(same[d,i]-positive[d,i])) for d,i in sorted(all_pages)]
    return dict(summary=summary,pages=per_page)


def run(out,paths):
    if len(set(p.stem for p in paths))!=len(paths) or not all(p.is_file() for p in paths):
        raise ValueError("Provide existing JSONL files with distinct names")
    out.mkdir(parents=True,exist_ok=False)
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            result=audit(json.loads(line) for line in stream if line.strip())
        save(out/(path.stem+".json"),dict(input_sha256=digest(path),**result))
        print(path.stem,result["summary"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("files",nargs="+",type=Path)
    args=parser.parse_args()
    run(args.output,args.files)
