from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
p=Path(__file__).resolve().parent
b=p.parent/'lanjutan/bukti'
def old(n,st):
 f=np.load(b/f'{n}_{st}_pred.npz')
 z=np.load(b/f'{n}_{st}_pred2.npz')
 k=len(f['y'])//100*100
 g=z['gain'][:k].reshape(-1,100)
 a=np.arange(len(g))[:,None]
 rng=np.random.default_rng(73 if st=='uji' else 41)
 c=np.load(b/'kalibrasi.npy');med=np.median(c)
 dur=rng.choice(np.load(b/'layanan.npy'),g.shape)/med
 w=np.sort((rng.choice(c,(4000,10))/med).cumsum(1),axis=0)
 h=np.linspace(2,8,100)
 P=np.stack([np.searchsorted(t,h,side='right')/len(w) for t in w.T])
 ix=np.stack([linear_sum_assignment(row*P,maximize=True)[1] for row in g])
 ok=dur[a,ix].cumsum(1)<=h[ix]
 v=z['p'][:k].reshape(g.shape)>=z['u'];q=z['q'][:k].reshape(g.shape)>=z['v']
 local=v.ravel().copy()
 v[a,ix]=np.where(ok,q[a,ix],v[a,ix])
 v=v.ravel();y=f['y'][:k].astype(bool)
 control=pd.read_csv(b/f'{n}_{st}_r7.csv',index_col=0).loc['posisi2']
 assert ((v&~y).sum(),(~v&y).sum())==(control.fp,control.fn)
 base=np.load(p.parent/'lanjutan/raw'/f'{n}_base.npz')
 ix=f['idx'][:k]
 assert np.array_equal(y,base['y'][ix])
 np.savez(p/'input'/((n if st=='uji' else n+'d')+'.npz'),x=base['x'][ix],y=y,t=f['t'][:k],family=f['family'][:k],base=v,local=local)
 print(n,st,k,'ok',flush=True)
if __name__=='__main__':
 for n in 'CN':
  for st in ['uji','dev']:old(n,st)
