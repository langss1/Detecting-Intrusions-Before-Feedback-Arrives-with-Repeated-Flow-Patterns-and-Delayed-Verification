import numpy as np,joblib,time
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
p=Path(__file__).resolve().parent
o=p.parent/'lanjutan'
old=p.parent/'validasi_R3'/'hasil'
def measure(n):
 tic=time.perf_counter()
 src=np.load(old/f'{n}_uji_clock.npz')
 dev=np.load(old/f'{n}_dev_clock.npz')
 x=np.load(o/'raw'/f'{n}_base.npz')['x']
 hist=np.load(o/'raw'/f'{n}_h.npy',mmap_mode='r')
 a,c,g,u,v,_=joblib.load(o/'raw'/f'{n}_model2.joblib')
 z=np.load(o/'bukti'/f'{n}_uji_pred.npz')
 idx=z['idx'];t=z['t']
 h=np.linspace(2,8,100)
 d=dev['delay'].ravel()
 paths=np.random.default_rng(73).choice(d,(4000,10)).cumsum(1)
 prob=np.array([np.searchsorted(np.sort(col),h*np.median(d),'right')/4000 for col in paths.T])
 limits=np.median(dev['prep'])+h*np.median(d)
 rng=np.random.default_rng(501)
 seq=rng.permutation(np.repeat([0,1],250))
 delays=np.zeros((500,2,2,10));prep=np.zeros((500,2,2));tc=np.zeros((500,100))
 for r in range(-10,500):
  j=max(0,r)
  loc=100*src['ids'][j]+np.arange(100)
  ix=idx[loc]
  tc[j]=t[loc]
  for pos,policy in enumerate([seq[j],1-seq[j],1-seq[j],seq[j]]):
   start=time.perf_counter_ns()
   m=x[ix];pr=a.predict_proba(m)[:,1]
   gain=g.predict(np.column_stack([m,pr,abs(pr-u)]))
   order=linear_sum_assignment(gain*prob,maximize=True)[1]
   sort=np.argsort(-gain[order],kind='stable') if policy else np.arange(10)
   queue=order[sort]
   begin=time.perf_counter_ns();times=[begin];resp=[]
   for i in queue:
    feat=np.concatenate((m[i],hist[ix[i]]))[None,:]
    resp.append(c.predict_proba(feat)[0,1]>=v)
    times.append(time.perf_counter_ns())
   assert np.array_equal(src['order'][j],order) and np.array_equal(src['init'][j],pr>=u)
   assert np.array_equal(src['expert'][j,sort],resp)
   if r>=0:
    delays[j,pos//2,policy,sort]=np.diff(times)/1e6
    prep[j,pos//2,policy]=(begin-start)/1e6
  if r%100==99:print(n,r+1,round(time.perf_counter()-tic,2),flush=True)
 assert (prep>0).all() and (delays>0).all()
 np.savez_compressed(p/'input'/f'{n}_clock.npz',t=tc,delays=delays,prep=prep,limits=limits,first=seq,**{k:src[k] for k in ['order','init','expert','y','gain','ids']})
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for n in 'NC':measure(n)
