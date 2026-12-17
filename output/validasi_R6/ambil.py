from pathlib import Path
import requests,concurrent.futures as cf,hashlib,time
p=Path(__file__).resolve().parent/'raw'
urls={}
for key,d in zip('EFGHI',['Wednesday-14-02','Friday-16-02','Wednesday-21-02','Friday-02-03','Thursday-22-02']):
 urls[key+'.csv']='c01dsnap/CIC-IDS2018/resolve/236baa10495af451de38485123a90f60e7632bbd/'+d+'-2018_TrafficForML_CICFlowMeter.csv'
def fetch(k):
 path=p/k
 if path.exists():return
 for i in range(3):
  try:
   with requests.get('https://huggingface.co/datasets/'+urls[k],stream=True,timeout=100) as r:
    print(k,r.status_code,flush=True);r.raise_for_status()
    part=path.with_suffix('.part')
    with part.open('wb') as f:
     for x in r.iter_content(1024**2):f.write(x)
    assert part.stat().st_size>10**6
    part.rename(path)
    with path.open('rb') as f:print(k,path.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
    return
  except Exception as e:print(k,str(e)[:55],flush=True);time.sleep(2)
if __name__=='__main__':
 p.mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(3) as t:list(t.map(fetch,list(urls)[::-1]))
