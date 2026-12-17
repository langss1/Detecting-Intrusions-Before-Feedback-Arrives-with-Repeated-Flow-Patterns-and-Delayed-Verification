from pra import scores as forest_scores,mask
from konfirmasi import emit
from filter6 import *
import joblib
fresh.extend(['R9','S9'])
def convert(n):
 path=p/'raw'/(n[0]+'.csv')
 cols=['Flow Duration','Total Length of Fwd Packets','Total Length of Bwd Packets','Total Fwd Packets','Total Backward Packets','Fwd Packet Length Max','Fwd Packet Length Min','Bwd Packet Length Max','Bwd Packet Length Min','Flow IAT Mean','Flow IAT Std','SYN Flag Count','RST Flag Count','PSH Flag Count','ACK Flag Count','FIN Flag Count','Fwd Header Length','Bwd Header Length','Init_Win_bytes_forward','Init_Win_bytes_backward','Active Mean','Idle Mean','Protocol','Destination Port']
 parts=[];tot=0;labels={}
 for a in pd.read_csv(path,usecols=lambda x:x.strip() in cols+['Timestamp','Label'],chunksize=150000,low_memory=False,encoding='latin1'):
  a.columns=a.columns.str.strip()
  tot+=len(a);ts=pd.to_datetime(a.Timestamp,format='mixed',errors='coerce')
  a=a.loc[ts.notna()&a.Label.notna()].copy();ts=ts[a.index]
  x=a[cols].apply(pd.to_numeric,errors='coerce').to_numpy('float32')
  x[:,-2]=np.select([x[:,-2]==6,x[:,-2]==17],[0,2],default=1)
  good=np.isfinite(x).all(1)&(x[:,0]>=0)&(x[:,3]>=0)&(x[:,4]>=0)
  t=ts.astype('int64').to_numpy()//10**9+np.ceil(x[:,0]/1e6).astype('int64')
  f=a.Label.str.strip().str.lower()
  for v in f.unique():labels.setdefault(v,len(labels))
  parts.append((x[good],t[good],f.map(labels).to_numpy('int16')[good]))
  if len(parts)%10==0:print(n,tot,flush=True)
 x,t,ids=[np.concatenate(c) for c in zip(*parts)];del parts
 valid=len(t)
 ix=np.argsort(t,kind='stable')[:valid//100*100]
 x=x[ix];t=t[ix];ids=ids[ix];t-=t[0]
 y=ids!=labels['benign']
 model,_,_,u,_,_=joblib.load(p.parent/'lanjutan/raw/C_model2.joblib')
 local=np.concatenate([model.predict_proba(x[i:i+150000])[:,1]>=u for i in range(0,len(t),150000)])
 pd.DataFrame(dict(family=list(labels.values()),label=list(labels))).to_csv(o/(n+'_family.csv'),index=False)
 np.savez(p/'input'/(n+'.npz'),x=x,t=t,y=y,base=local,local=local,family=ids)
 print(n,tot,valid,len(ix),flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:
  if not (p/'input'/(n+'.npz')).exists():convert(n)
  if not (o/(n+'_300_73.npz')).exists():forest_scores(n,300,73)
  if not (o/(n+'_signal.npz')).exists():
   s=mask(np.load(p/'input'/(n+'.npz'))['x'],n)
   np.savez_compressed(o/(n+'_signal.npz'),s=s)
  if not (o/'bukti'/(n+'.npz')).exists():emit(n)
  print(n,'ready',flush=True)

