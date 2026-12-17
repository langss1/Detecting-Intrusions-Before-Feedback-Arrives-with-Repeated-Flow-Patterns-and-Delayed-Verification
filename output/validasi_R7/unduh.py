import requests,concurrent.futures as cf,hashlib,time
from pathlib import Path
p=Path(__file__).resolve().parent/'raw'
def download(item):
 k,date=item
 path=p/(k+'.csv')
 temp=path.with_suffix('.part')
 url='https://huggingface.co/datasets/c01dsnap/CIC-IDS2018/resolve/236baa10495af451de38485123a90f60e7632bbd/'+date+'-2018_TrafficForML_CICFlowMeter.csv'
 for i in range(4):
  try:
   if path.exists():return
   with requests.get(url,stream=True,timeout=120) as r:
    print(k,r.status_code,flush=True);r.raise_for_status()
    with temp.open('wb') as f:
     for x in r.iter_content(1024**2):f.write(x)
    assert temp.stat().st_size>10**6
    temp.rename(path)
    with path.open('rb') as f:print(k,path.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
   return
  except Exception as e: print(k,type(e).__name__,str(e)[:45],flush=True);time.sleep(2)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(3) as pool:list(pool.map(download,zip('JKLMNOP',['Thuesday-20-02','Thursday-15-02','Friday-23-02','Wednesday-28-02','Thursday-01-03'])))
