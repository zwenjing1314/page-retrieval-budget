"""Four revision-bound public viewer assets, only for training correctness."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request
from urllib.parse import urlsplit

REVISION='e13d3594064836f7fd69fad7e3d2b51065b335c7'
root=Path(__file__).parent/'data'/f'viewer-smoke-{REVISION}'
root.mkdir(parents=True,exist_ok=False)
source=Path(__file__).parent/'sources/audit-20261116T055355Z/dataset-sample.json'
records=json.loads(source.read_text())['rows'][:4]

def fetch(entry):
    index=entry['row_idx']; row=entry['row']; url=row['image']['src']
    if f'/--/{REVISION}/--/' not in url: raise ValueError('Unpinned image URL')
    data=urllib.request.urlopen(url,timeout=60).read()
    name=f'row-{index}.jpg';(root/name).write_bytes(data)
    return dict(row_index=index,image=name,query=row['query'],source=row['source'],
                image_filename=row['image_filename'],bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                asset_url=urlsplit(url)._replace(query='').geturl())

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(fetch,records))
manifest=dict(dataset='vidore/colpali_train_set',revision=REVISION,split='train',rows=rows,
              representation='HF dataset viewer JPEG assets; not a byte-identical original parquet extraction',
              purpose='stage1 correctness only; never model selection or final training')
(root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(root);print('Downloaded bytes:',sum(x['bytes'] for x in rows))
