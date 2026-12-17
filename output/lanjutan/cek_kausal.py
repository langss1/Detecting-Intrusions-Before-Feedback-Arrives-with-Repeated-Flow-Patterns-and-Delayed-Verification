from umpan import keys,o
from collections import defaultdict,deque
import numpy as np,pandas as pd,pyarrow.parquet as pq
def check(n):
 d=np.load(o/'bukti'/f'{n}_uji_pred.npz')
 m=len(d['y'])//100*100
 v=keys(n,d,m)
 t=d['t'][:m];y=d['y'][:m].astype('int64')
 a=np.load(o/'bukti'/f'{n}_uji_memori.npz')
 req=a['contoh']
 assert len(np.unique(req))==m//50 and (req//100==np.arange(m//100)[:,None]).all()
 available=t[req[:,0]//100*100+99]+300+(60 if n=='C' else 1)
 print('korpus',n,'sampel',req.size,'tersedia',2*(available<t[-1]).sum(),'sumber aktif',len(np.unique(v['sumber'][y==1])))
 def audit(field):
  u=v[field];counts=a[f'{field}_2_300']
  state=defaultdict(lambda:[0,0])
  l=r=0;good=np.empty_like(counts)
  for i,t0 in enumerate(t):
   while r<len(req) and available[r]<t0:
    for j in req[r]:
     h=state[u[j]]
     h[0]+=1;h[1]+=y[j]
    r+=1
   while l<r and available[l]<t0-3600:
    for j in req[l]:
     h=state[u[j]]
     h[0]-=1;h[1]-=y[j]
    l+=1
   good[i]=state.get(u[i],(0,0))
  assert (good==counts).all()
  return (good[:,0]>=3)&(good[:,0]==good[:,1])
 origin=audit('sumber');service=audit('layanan')
 print('cek',n,'OK',m,'dukungan asal',origin.sum(),'kelompok',len(np.unique(v['sumber'][origin])), 'positif salah',sum(origin&(y==0)),'dukungan layanan',service.sum())
 fam=d['family'][:m]
 out=[]
 for k in np.unique(fam):
  ids=fam==k
  num_per_source=np.unique(v['sumber'][ids],return_counts=True)[1]
  out.append(dict(family=int(k),count=ids.sum(),attacks=y[ids].sum(),sources=len(num_per_source),top_share=max(num_per_source)/ids.sum(),source_flag=sum(origin[ids]),service_flag=sum(service[ids])))
 f=pd.DataFrame(out);f.to_csv(o/'bukti'/f'{n}_cakupan.csv',index=False)
 print(f.to_string(index=False),flush=True)
if __name__=='__main__':
 for n in 'CN':check(n)
