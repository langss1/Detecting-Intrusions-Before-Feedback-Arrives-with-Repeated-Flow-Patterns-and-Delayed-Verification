import requests,concurrent.futures,hashlib
from pathlib import Path
import pyarrow.parquet as pq
o=Path(__file__).parent/'raw'
def get(args):
 name,repo,branch,file,n=args
 p=o/(name+'.parquet')
 if not p.exists():
  with requests.get('https://huggingface.co/datasets/'+repo+'/resolve/'+branch+'/Network-Flows/'+file+'_Flow.parquet',stream=True,timeout=90) as r:
   print(name,r.status_code,flush=True)
   r.raise_for_status()
   part=p.with_suffix('.part')
   with part.open('wb') as f:
    for x in r.iter_content(1024**2):f.write(x)
   assert part.stat().st_size==n,part.stat().st_size
   part.rename(p)
 a=pq.ParquetFile(p)
 with p.open('rb') as f:print(name,a.metadata.num_rows,hashlib.file_digest(f,'sha256').hexdigest(),a.schema.names,flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as t:list(t.map(get,[('N','rdpahalavan/UNSW-NB15','25ecbc46f36eba3f2637544977904207036ac776','UNSW',183375358),('C','rdpahalavan/CIC-IDS2017','eee96b6abc2c4bb621fd67679a4aa24bddc4be6a','CICIDS',369814810)]))
