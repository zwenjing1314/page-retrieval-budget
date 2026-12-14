"""Download one pinned official shard (~638 MB), not the 52.7 GB collection."""
from pathlib import Path
import urllib.request
import hashlib
import json
import time

REVISION = "e13d3594064836f7fd69fad7e3d2b51065b335c7"
NAME = "train-00000-of-00082.parquet"

def main():
    root=Path(__file__).parent/"data"/REVISION
    root.mkdir(parents=True,exist_ok=True)
    target=root/NAME
    if target.exists(): raise FileExistsError(target)
    tree_url=f"https://huggingface.co/api/datasets/vidore/colpali_train_set/tree/{REVISION}/data"
    tree=json.load(urllib.request.urlopen(tree_url,timeout=60))
    entry=next(x for x in tree if x['path']==f'data/{NAME}')
    url=f"https://huggingface.co/datasets/vidore/colpali_train_set/resolve/{REVISION}/data/{NAME}"
    digest=hashlib.sha256();start=time.perf_counter()
    with urllib.request.urlopen(url,timeout=120) as response, target.with_suffix('.part').open('xb') as stream:
        while chunk:=response.read(8*1024*1024):
            stream.write(chunk);digest.update(chunk)
    part=target.with_suffix('.part')
    if part.stat().st_size!=entry['size']: raise ValueError('Size mismatch')
    if digest.hexdigest()!=entry['lfs']['oid']: raise ValueError('LFS SHA256 mismatch')
    part.rename(target)
    record=dict(dataset='vidore/colpali_train_set',revision=REVISION,url=url,bytes=target.stat().st_size,
                sha256=digest.hexdigest(),elapsed_seconds=time.perf_counter()-start,purpose='stage1 correctness only',entry=entry)
    (root/'download-manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))

if __name__=='__main__': main()
