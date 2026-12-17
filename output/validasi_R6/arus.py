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
 g=1 if n[0]=='N' else 60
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
  for z,end in enumerate([None,-2]):
   if z and (d!=300 or seed not in [73,41]):continue
   m=ExtraTreesClassifier(n_estimators=32,n_jobs=1,random_state=73,min_samples_leaf=1)
   m.fit(x[f,:end],y[f])
   prob[z,i:j]=m.predict_proba(x[i:j,:end])[:,-1]
 tag=n+'_'+str(d)+'_'+str(seed)
 np.savez_compressed(o/(tag+'.npz'),prob=prob,seen=seen,idx=idx,reveal=r,y=y,base=base,local=data['local'],t=t,family=data['family'])
 print(tag,len(splits)-1,round(time.perf_counter()-start,2),flush=True)
 evaluate(tag)
def rules(z):
 base=z['base'];q,h=z['prob']
 return {'local':z['local'],'base':base,'ET':np.where(np.isnan(q),base,q>=.5),'gate':np.where((q>=.75)|(q<=.05),q>=.75,base),'plus':base|(q>=.85),'noport':np.where((h>=.75)|(h<=.05),h>=.75,base),'plusNP':base|(h>=.85)}
def evaluate(tag):
 z=dict(np.load(o/(tag+'.npz')))
 y=z['y'];base=z['base'];a=[]
 for key,v in rules(z).items():
  if key in ['noport','plusNP'] and (tag.split('_')[1]!='300' or tag.split('_')[2] not in ['73','41']):continue
  fn=(~v&y).sum();fp=(v&~y).sum()
  a.append((key,len(y),y.sum(),fp,fn,100*(1-fn/y.sum()),100*fp/(~y).sum(),1000*(fp+3*fn)/len(y),(v&~base&y).sum(),(~v&base&y).sum()))
 r=pd.DataFrame(a,columns='policy n attacks fp fn recall fpr J recovered lost'.split())
 r.to_csv(o/(tag+'.csv'),index=False)
 print(r.iloc[:,[0,5,6,7]].round(3).to_string(index=False),flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:
  scores(n)
  if not n.endswith('d'):scores(n,60)
