"""Audit existing official splits, downloading text metadata, never images."""
from audit_data_metadata import ROOT, REVISION, read_entry
from pathlib import Path
import collections
import concurrent.futures
import json
import sys
import time
import hashlib

out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
resume=Path(sys.argv[2]) if len(sys.argv)>2 else None
tree=json.loads((ROOT/'sources/audit-20261116T055355Z/dataset-tree.json').read_text())
entries=[e for e in tree if e['path'].endswith('.parquet')]
start=time.perf_counter()
def work(entry):
    name=Path(entry['path']).name
    if resume is not None and (resume/(name+'.json')).exists():
        rows=json.loads((resume/(name+'.json')).read_text(encoding='utf-8'));nbytes=0
    elif name=='train-00000-of-00082.parquet':
        # Reuse the already verified metadata, avoiding redundant requests.
        rows=json.loads((ROOT/'runs/data-entry-metadata-20261116-01/rows.json').read_text(encoding='utf-8'));nbytes=0
    else: rows,nbytes=read_entry(entry)
    for i,row in enumerate(rows): row.update(shard=name,row_in_shard=i,split=name.split('-')[0])
    (out/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    return rows,nbytes
allrows=[];network_bytes=0;errors=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    futures={pool.submit(work,e):e for e in entries}
    for i,future in enumerate(concurrent.futures.as_completed(futures)):
        try:
            rows,nbytes=future.result();allrows.extend(rows);network_bytes+=nbytes
        except Exception as exc:
            errors.append({'shard':futures[future]['path'],'error':repr(exc)})
        (out/'progress.json').write_text(json.dumps({'finished_shards':i+1,'failed_shards':len(errors),'total_shards':len(entries),'network_bytes':network_bytes}))
def pages(split):return {(r['source'],r['image_filename']) for r in allrows if r['split']==split}
def normquery(r):return ' '.join((r['query'] or '').casefold().split())
def queries(split):return {normquery(r) for r in allrows if r['split']==split}
def known_document(row):
    name=row['image_filename'] or ''
    if row['source']=='pdf' and '.pdf/' in name:return ('pdf',name.split('.pdf/')[0]+'.pdf')
    if row['source']=='arxiv_qa' and '/' in name and '_' in name:return ('arxiv',Path(name).stem.rsplit('_',1)[0])
    return None
documents={split:{d for r in allrows if r['split']==split and (d:=known_document(r))} for split in ['train','test']}
page_overlap=pages('train')&pages('test');query_overlap=queries('train')&queries('test')
document_overlap=documents['train']&documents['test']
report=dict(revision=REVISION,shards=len(entries)-len(errors),expected_shards=len(entries),complete=not errors,errors=errors,row_counts=dict(collections.Counter(r['split'] for r in allrows)),
    sources=dict(collections.Counter(r['source'] for r in allrows)),network_bytes=network_bytes,
    seconds=time.perf_counter()-start,train_test_shared_page_ids=len(page_overlap),
    train_test_shared_exact_query_strings=len(query_overlap),train_test_shared_known_document_ids=len(document_overlap),
    known_document_rows=sum(known_document(r) is not None for r in allrows),
    limitation='Image duplicates across different IDs, unknown document mappings and external-evaluation overlap remain unaudited')
(out/'overlaps.json').write_text(json.dumps(dict(pages=sorted(page_overlap),queries=sorted(query_overlap),known_documents=sorted(document_overlap)),indent=2),encoding='utf-8')
(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(out/'code-sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'audit_data_metadata.py']},indent=2))
print(json.dumps(report,indent=2))
if errors:sys.exit(1)
