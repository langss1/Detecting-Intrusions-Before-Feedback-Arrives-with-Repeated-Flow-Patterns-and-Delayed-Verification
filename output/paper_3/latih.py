"""Nilai informasi riwayat koneksi pada UNSW-NB15, simulasi offline."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor

out=Path(__file__).resolve().parent
data=out.parent/"experiments_20261216"/"data"
base="dur spkts dpkts sbytes dbytes rate sttl dttl sload dload sloss dloss sinpkt dinpkt sjit djit swin dwin tcprtt synack ackdat smean dmean".split()
context="ct_srv_src ct_dst_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm ct_src_ltm ct_srv_dst".split()
full=base+context
def read(split,n):
    df=pd.read_csv(data/f"unsw_{split}.csv",usecols=full+["label"])
    assert len(df)==n and not df.isna().any().any()
    df["key"]=pd.util.hash_pandas_object(df[full],index=False)
    return df.drop_duplicates("key")
import sqlite3,time,psutil,sys
start=time.perf_counter()
data=out.parent.parent/'experiments_20261216'/'data'
tr=read("test",175341)
train,rest=train_test_split(tr,test_size=.4,random_state=41,stratify=tr.label)
val,dev=train_test_split(rest,test_size=.5,random_state=41,stratify=rest.label)
def service(d,seed):
 db=sqlite3.connect(':memory:')
 db.execute('create table ctx (i integer primary key,'+','.join(context)+')')
 db.executemany('insert into ctx values(?,?,?,?,?,?,?,?)', ((i,*r) for i,r in enumerate(d[context].itertuples(index=False,name=None))))
 times=[]
 for k in np.random.default_rng(seed).permutation(len(d)):
  i=int(k)
  t=time.perf_counter_ns()
  row=db.execute('select * from ctx where i=?',(i,)).fetchone()
  times.append(time.perf_counter_ns()-t)
  assert row[0]==i
 db.close()
 return np.array(times)
def init():
 tm=np.load(out/'kalibrasi.npy') if (out/'kalibrasi.npy').exists() else service(val,41)
 np.save(out/'kalibrasi.npy',tm)
 models=[]
 for f in [base,full]:
  models.append(RandomForestClassifier(n_estimators=80,min_samples_leaf=4,n_jobs=2,random_state=41).fit(train[f],train.label))
 def predict(d):
  return [m.predict_proba(d[f])[:,1] for m,f in zip(models,[base,full])]
 def features(d,p):
  return np.column_stack([d[base],p,abs(p-.5)])
 a,b=predict(val)
 z=val.label.to_numpy()
 delta=(((a>=.5)!=z)*1-((b>=.5)!=z)*1)*(1+2*z)
 kw=dict(n_estimators=80,min_samples_leaf=40,random_state=41,n_jobs=2)
 router=RandomForestRegressor(**kw).fit(features(val,a),delta)
 rng=np.random.default_rng(41)
 slack=rng.choice(np.linspace(2,8,100),len(val))
 slots=rng.integers(0,10,len(val))
 tt=rng.choice(tm,(len(val),10)).cumsum(axis=1)/np.median(tm)
 direct=RandomForestRegressor(**kw).fit(np.column_stack([features(val,a),slack]),delta*(tt[np.arange(len(val)),slots]<=slack))
 for stage in [sys.argv[1]]:
  d=dev
  if stage=='uji':
   d=read("train",82332)
   d=d[~d.key.isin(tr.key)]
  d=d.sample(frac=1,random_state=41 if stage=='dev' else 73)
  t=service(d,73 if stage=='dev' else 123)
  p,q=predict(d)
  x=features(d,p)
  h=np.resize(np.linspace(2,8,100),len(p))
  pd.DataFrame(dict(idx=d.index,y=d.label,p=p,q=q,gain=router.predict(x),direct=direct.predict(np.column_stack([x,h])),slack=h,ns=t)).to_csv(out/(stage+'.csv'),index=False)
  print(stage,len(d),len(train),len(val),np.quantile(tm,[.5,.95,.99]),np.quantile(t,[.5,.95,.99]),time.perf_counter()-start,time.process_time(),psutil.Process().memory_info().peak_wset)
init()


