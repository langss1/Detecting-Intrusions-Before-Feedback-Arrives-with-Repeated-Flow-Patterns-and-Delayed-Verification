import time,sys,numpy as np,pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
p=Path(__file__).resolve().parent
o=p/'hasil'
def scores(n,d=300,seed=None):
 start=time.perf_counter()
 data=np.load(p/'input'/f'{n}.npz')
 t=data['t'].astype('int64');x=data['x'];y=data['y'].astype(bool);base=data['base']
 if seed is None:seed=41 if n.endswith('d') else 73
 rng=np.random.default_rng(seed);B=len(t)//100
 idx=(np.argsort(rng.random((B,100)),axis=1)[:,:2]+100*np.arange(B)[:,None]).ravel()
 g=60
 r=t[99::100].repeat(2)+d+g
 origin=t[::100]
 avail=r.searchsorted(origin,side='left')
 splits=[];k0=0;now=0
 for i,k in enumerate(avail):
  if k>=96 and (not k0 or k-k0>=256 or (origin[i]-now>=120 and k-k0>=40)):
   splits.append((100*i,k));k0=k;now=origin[i]
 splits.append((len(t),len(idx)))
 prob=np.full((2,len(y)),np.nan,dtype='float32')
 seen=np.zeros(len(y),np.int32)
 for (i,k),(j,_) in zip(splits,splits[1:]):
  f=idx[max(0,k-8192):k]
  assert (r[:k]<t[i]).all() and f.max()<i
  seen[i:j]=k
  if not y[f].any():
   prob[:,i:j]=0;continue
  for z,end in enumerate([None]):
   if z and (d!=300 or seed not in [73,41]):continue
   m=ExtraTreesClassifier(n_estimators=32,n_jobs=1,random_state=73,min_samples_leaf=1)
   m.fit(x[f,:end],y[f])
   prob[z,i:j]=m.predict_proba(x[i:j,:end])[:,-1]
 tag=n+'_'+str(d)+'_'+str(seed)
 np.savez_compressed(o/(tag+'.npz'),prob=prob,seen=seen,idx=idx,reveal=r,y=y,base=base,local=data['local'],t=t,family=data['family'])
 print(tag,len(splits)-1,round(time.perf_counter()-start,2),flush=True)


def mask(x,n,ix=None):
 ok=(x[:,-2]==(2 if n in ('N','Nd') else 0))&(x[:,3]==1)&(x[:,4]==1)&(x[:,1]+x[:,2]<=128)
 if ix is None:ix=np.arange(len(x))
 a=np.where(ok[ix],x[ix,-1],-1).reshape(-1,100)
 b=np.sort(a,axis=1)
 count=(a>=0).sum(1)
 u=(b[:,0]>=0).astype(int)+(np.diff(b,axis=1)>0).sum(1)
 return ok&np.repeat((u>=40)&(u>=.6*count),100)[ix.argsort()]

import joblib

def load(n):
 st=time.perf_counter()
 path=p/'raw'/(n[0]+'.csv')
 cols=['Flow Duration','TotLen Fwd Pkts','TotLen Bwd Pkts','Tot Fwd Pkts','Tot Bwd Pkts','Fwd Pkt Len Max','Fwd Pkt Len Min','Bwd Pkt Len Max','Bwd Pkt Len Min','Flow IAT Mean','Flow IAT Std','SYN Flag Cnt','RST Flag Cnt','PSH Flag Cnt','ACK Flag Cnt','FIN Flag Cnt','Fwd Header Len','Bwd Header Len','Init Fwd Win Byts','Init Bwd Win Byts','Active Mean','Idle Mean','Protocol','Dst Port']
 parts=[];tot=0;labels={}
 for a in pd.read_csv(path,usecols=cols+['Timestamp','Label'],low_memory=False,chunksize=200000):
  tot+=len(a)
  ts=pd.to_datetime(a.Timestamp,format='%d/%m/%Y %H:%M:%S',errors='coerce')
  a=a.loc[ts.notna()&a.Label.notna()].copy()
  ts=ts[a.index]
  x=a[cols].apply(pd.to_numeric,errors='coerce').to_numpy('float32')
  x[:,-2]=np.select([x[:,-2]==6,x[:,-2]==17],[0,2],default=1)
  good=np.isfinite(x).all(1)&(x[:,0]>=0)&(x[:,3]>=0)&(x[:,4]>=0)
  t=ts.astype('int64').to_numpy()//10**9+43200*(ts.dt.hour.to_numpy()<8)+np.ceil(x[:,0]/1e6).astype('int64')
  f=a.Label.str.strip().str.lower()
  for v in f.unique():labels.setdefault(v,len(labels))
  parts.append((x[good],t[good],f.map(labels).to_numpy('int16')[good]))
  if len(parts)%5==0:print(n,tot,flush=True)
 x,t,ids=[np.concatenate(c) for c in zip(*parts)];del parts
 valid=len(t)
 ix=np.argsort(t,kind='stable')[:valid//100*100]
 x=x[ix];t=t[ix];ids=ids[ix];t-=t[0]
 y=ids!=labels['benign']
 model,_,_,u,_,_=joblib.load(p.parent/'lanjutan/raw/C_model2.joblib')
 local=np.concatenate([model.predict_proba(x[i:i+200000])[:,1]>=u for i in range(0,len(t),200000)])
 pd.DataFrame(dict(family=list(labels.values()),label=list(labels))).to_csv(o/(n+'_family.csv'),index=False)
 np.savez(p/'input'/(n+'.npz'),x=x,t=t,y=y,base=local,local=local,family=ids)
 print(n,tot,valid,len(ix),round(time.perf_counter()-st,2),flush=True)
if __name__=='__main__':
 for c in sys.argv[1]:
  n=c+'7'
  if not (p/'input'/(n+'.npz')).exists():load(n)
  if not (o/(n+'_300_73.npz')).exists():scores(n,300,73)
  s=mask(np.load(p/'input'/(n+'.npz'))['x'],n)
  np.savez_compressed(o/(n+'_signal.npz'),s=s)
  print(n,'ready',flush=True)

