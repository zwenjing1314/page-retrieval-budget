"""Export four trained pages as a flat FP16 index; no quality evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import os
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training/upstream/colpali'))
os.environ['HF_HUB_OFFLINE']='1'
import torch
from PIL import Image
from colpali_engine.models import ColPali,ColPaliProcessor
from compression import WardPool,page_representations

p=argparse.ArgumentParser();p.add_argument('--adapter',required=True);p.add_argument('--manifest',required=True)
p.add_argument('--output',required=True);p.add_argument('--base',required=True)
p.add_argument('--k',type=int,default=128)
p.add_argument('--query-policy',choices=['toolkit-id-ge4','attention-only'],default='toolkit-id-ge4')
args=p.parse_args()
if not 1 <= args.k <= 1024: raise ValueError('K must be between 1 and 1024')
out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(4)
start=time.perf_counter()
manifest_path=Path(args.manifest);manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
model=ColPali.from_pretrained(args.base,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa')
model.load_adapter(args.adapter);model.to('cuda').eval()
processor=ColPaliProcessor.from_pretrained(args.adapter,local_files_only=True)
pool=WardPool(args.k);pages=[];tokens=[];mapping=[]
for row in manifest['rows']:
    path=manifest_path.parent/row['image']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    batch=processor.process_images([Image.open(path).convert('RGB')]).to('cuda')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        outputs=model(**batch)
        inputs={'doc_'+k:v for k,v in batch.items()}
        representation=page_representations(outputs,inputs,model.config.image_token_index,pool)
    pages.append(representation.cpu().half())
    q=processor.process_queries([row['query']],max_length=50)
    tokens.append(dict(row_index=row['row_index'],document_sequence_length=int(batch['input_ids'].shape[1]),
        image_patches=int((batch['input_ids']==model.config.image_token_index).sum()),
        query_attention_tokens=int(q['attention_mask'].sum()),
        query_retained_tokens=int((q['attention_mask'].bool() & ((q['input_ids']>=4) if args.query_policy=='toolkit-id-ge4' else True)).sum()),
        query_exceeds_requested_max_length=q['input_ids'].shape[1]>50))
    mapping.append({'source':row['source'],'image_filename':row['image_filename']})
vectors=torch.cat(pages).numpy()
assert vectors.shape == (len(manifest['rows']),args.k,128)
assert torch.isfinite(torch.from_numpy(vectors)).all()
vectors.tofile(out/'pages.fp16')
(out/'page-id-map.json').write_text(json.dumps(mapping,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
layout=dict(dtype='float16',shape=list(vectors.shape),order='C',retrieval='exact single-stage MaxSim; no full-vector reranking',
    query_policy=args.query_policy,representation='original-embedding Euclidean Ward, live mean then L2 normalization')
(out/'layout.json').write_text(json.dumps(layout,separators=(',',':')),encoding='utf-8')
index_files=['pages.fp16','page-id-map.json','layout.json'];sizes={name:(out/name).stat().st_size for name in index_files}
report=dict(adapter=args.adapter,data_revision=manifest['revision'],tokens=tokens,
    k=args.k,query_policy=args.query_policy,command=sys.argv,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    raw_vector_bytes=vectors.nbytes,bytes_per_page=vectors[0].nbytes,index_file_bytes=sizes,
    total_flat_index_file_bytes=sum(sizes.values()),files_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in index_files},
    quality_evaluation=False,database_index_measured=False,wall_seconds=time.perf_counter()-start,
    mean_cpu_linkage_transfer_seconds=sum(pool.timings)/len(pool.timings))
(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
