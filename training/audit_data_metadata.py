"""Read one fixed parquet shard's metadata columns using bounded HTTP ranges."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import collections
import pyarrow.parquet as pq

REVISION='e13d3594064836f7fd69fad7e3d2b51065b335c7'
ROOT=Path(__file__).parent

class RangeFile(io.RawIOBase):
    def __init__(self,url,size):
        super().__init__();self.url=url;self.size=size;self.position=0;self.bytes_read=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        return self.position
    def read(self,size=-1):
        size=min(self.size-self.position,size if size>=0 else self.size)
        if size<=0:return b''
        if self.bytes_read+size>16*1024**2:raise RuntimeError('16 MiB metadata request cap reached')
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={self.position}-{self.position+size-1}'})
        with urllib.request.urlopen(request,timeout=90) as response:
            if response.status!=206:raise RuntimeError(f'Server did not honor range: {response.status}')
            expected=f'bytes {self.position}-{self.position+size-1}/{self.size}'
            if response.headers.get('Content-Range')!=expected:raise RuntimeError('Incorrect Content-Range')
            payload=response.read(size)
        if len(payload)!=size:raise RuntimeError('Incorrect range response length')
        self.position+=size;self.bytes_read+=size
        return payload

def read_entry(entry):
    url=f"https://huggingface.co/datasets/vidore/colpali_train_set/resolve/{REVISION}/{entry['path']}"
    stream=RangeFile(url,entry['size'])
    rows=pq.ParquetFile(stream).read(columns=['image_filename','query','source','page']).to_pylist()
    return rows,stream.bytes_read


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    tree=json.loads((ROOT/'sources/audit-20261116T055355Z/dataset-tree.json').read_text())
    entry=next(x for x in tree if x['path']=='data/train-00000-of-00082.parquet')
    rows,nbytes=read_entry(entry)
    (out/'rows.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'rows':len(rows),'http_bytes':nbytes}))
