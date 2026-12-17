from akhir import *
import joblib
def load(n):
 st=time.perf_counter()
 path=p/'raw'/(n[0]+'.csv')
 cols=['Flow Duration','TotLen Fwd Pkts','TotLen Bwd Pkts','Tot Fwd Pkts','Tot Bwd Pkts','Fwd Pkt Len Max','Fwd Pkt Len Min','Bwd Pkt Len Max','Bwd Pkt Len Min','Flow IAT Mean','Flow IAT Std','SYN Flag Cnt','RST Flag Cnt','PSH Flag Cnt','ACK Flag Cnt','FIN Flag Cnt','Fwd Header Len','Bwd Header Len','Init Fwd Win Byts','Init Bwd Win Byts','Active Mean','Idle Mean','Protocol','Dst Port']
 a=pd.read_csv(path,usecols=cols+['Timestamp','Label'],low_memory=False)
 n0=len(a)
 ts=pd.to_datetime(a.Timestamp,format='%d/%m/%Y %H:%M:%S',errors='coerce')
 a=a.loc[ts.notna()&a.Label.notna()].copy()
 x=a[cols].apply(pd.to_numeric,errors='coerce').to_numpy('float32')
 x[:,-2]=np.select([x[:,-2]==6,x[:,-2]==17],[0,2],default=1)
 good=np.isfinite(x).all(1)&(x[:,0]>=0)&(x[:,3]>=0)&(x[:,4]>=0)
 print(n,'hours',sorted(ts.dt.hour.dropna().unique()),flush=True)
 t=ts[a.index].astype('int64').to_numpy()//10**9+43200*(ts[a.index].dt.hour.to_numpy()<8)+np.ceil(x[:,0]/1e6).astype('int64')
 f=a.Label.str.strip().str.lower().to_numpy()
 ix=np.flatnonzero(good)
 ix=ix[np.argsort(t[ix],kind='stable')]
 k=len(ix)//100*100
 ix=ix[:k]
 x=x[ix];t=t[ix];t-=t[0]
 cat,ids=np.unique(f[ix],return_inverse=True)
 assert 'benign' in cat
 y=f[ix]!='benign'
 model,_,_,u,_,_=joblib.load(p.parent/'lanjutan/raw/C_model2.joblib')
 local=model.predict_proba(x)[:,1]>=u
 pd.DataFrame(dict(family=np.arange(len(cat)),label=cat)).to_csv(o/(n+'_family.csv'),index=False)
 np.savez(p/'input'/(n+'.npz'),x=x,t=t,y=y,base=local,local=local,family=ids.astype('int16'))
 print(n,'raw',n0,'valid',good.sum(),'used',k,'seconds',t[-1],round(time.perf_counter()-st,2),flush=True)
if __name__=='__main__':
 for c in sys.argv[1]:
  n=c+"2"
  if not (p/'input'/(n+'.npz')).exists():load(n)
  for d,seed in [(300,73),(60,73),(300,101),(300,102)]:
   if not (o/f'{n}_{d}_{seed}.npz').exists():scores(n,d,seed)
   eval3(n,d,seed).to_csv(o/f'{n}_{d}_{seed}_final.csv',index=False)
