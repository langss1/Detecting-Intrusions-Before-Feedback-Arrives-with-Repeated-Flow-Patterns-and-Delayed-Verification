from pathlib import Path
import numpy as np,pandas as pd,joblib,time
from threadpoolctl import threadpool_limits
from scipy.optimize import linear_sum_assignment
root=Path(__file__).resolve().parent
b=root.parent/'lanjutan'
out=root/'hasil'
h=np.linspace(2,8,100)
def probs(times):
 d=np.random.default_rng(73).choice(times,(4000,10)).cumsum(1)
 return np.asarray([np.searchsorted(np.sort(v),h*np.median(times),'right')/4000 for v in d.T])
def measure(n):
 x=np.load(b/'raw'/(n+'_base.npz'))['x']
 hist=np.load(b/'raw'/(n+'_h.npy'),mmap_mode='r')
 a,c,g,u,v,w=joblib.load(b/'raw'/(n+'_model2.joblib'))
 prob=probs(np.load(b/'bukti/kalibrasi.npy'))
 for phase in ['dev','uji']:
  data=np.load(b/'bukti'/f'{n}_{phase}_pred.npz')
  z=np.load(b/'bukti'/f'{n}_{phase}_pred2.npz')
  blocks=np.arange(110) if phase=='dev' else np.linspace(0,len(data['idx'])//100-1,500,dtype=int)
  ids=data['idx'];y=data['y'];P=z['p'];Q=z['q'];G=z['gain']
  rec=[]
  for block in blocks:
   local=np.arange(100)+block*100
   idx=ids[local]
   start=time.perf_counter_ns()
   m=x[idx];p=a.predict_proba(m)[:,1]
   gain=g.predict(np.column_stack([m,p,abs(p-u)]))
   order=linear_sum_assignment(gain*prob,maximize=True)[1]
   begin=time.perf_counter_ns()
   times=[begin];answers=[]
   for i in order:
    features=np.concatenate((m[i],hist[idx[i]]))[None,:]
    answers.append(c.predict_proba(features)[0,1])
    times.append(time.perf_counter_ns())
   assert np.allclose(P[local],p) and np.allclose(Q[local[order]],answers) and np.allclose(G[local],gain)
   if phase=='dev' and block<10:continue
   rec.append((block,(begin-start)/1e6,np.diff(times)/1e6,order,gain[order],p>=u,np.array(answers)>=v,y[local].astype(bool)))
  ids0,prep,delay,order,gsel,init,exp,y0=map(np.array,zip(*rec))
  np.savez_compressed(out/f'{n}_{phase}_clock.npz',ids=ids0,prep=prep,delay=delay,order=order,gain=gsel,init=init,expert=exp,y=y0)
  if phase=='dev':prob=probs(delay.ravel())
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for n in 'NC':measure(n);print(n,flush=True)
