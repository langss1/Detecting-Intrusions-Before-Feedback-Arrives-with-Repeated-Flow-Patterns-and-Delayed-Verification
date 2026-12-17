from pathlib import Path
import numpy as np,pandas as pd,time,sys
from scipy.optimize import linear_sum_assignment
root=Path(__file__).resolve().parent
b=root.parent/'lanjutan'/'bukti'
out=root/'hasil'
out.mkdir(exist_ok=True)
def run(n):
 start=time.perf_counter()
 f=np.load(b/f'{n}_uji_pred.npz')
 z=np.load(b/f'{n}_uji_pred2.npz')
 B=len(f['y'])//100
 def grid(x):return x[:B*100].reshape(B,100)
 t,y=grid(f['t']),grid(f['y']).astype(bool)
 g=grid(z['gain'])
 p,q=grid(z['p']),grid(z['q'])
 init=p>=z['u']
 expert=q>=z['v']
 a=np.arange(B)[:,None]
 cal=np.load(b/'kalibrasi.npy')
 serv=np.load(b/'layanan.npy')
 med=np.median(cal)
 h=np.linspace(2,8,100)
 old=pd.read_csv(b/f'{n}_uji_r7.csv',index_col=0)
 rows=[];raw={}
 for seed in [73]+list(range(101,131)):
  rng=np.random.default_rng(seed)
  dur=rng.choice(serv,g.shape)/med
  w=np.sort((rng.choice(cal,(4000,10))/med).cumsum(1),axis=0)
  shuffle=np.lexsort((np.random.default_rng(seed+1000).random(g.shape),t),axis=1)
  assert np.array_equal(t[a,shuffle],t)
  ident=np.broadcast_to(np.arange(100),t.shape)
  for mode,clock,ix in [('base',h,ident),('shuffle',h,shuffle),('short',.5*h,ident),('long',2*h,ident),('flat',np.full(100,5.),ident),('cap',h,ident)]:
   if seed==73 and mode!='base':continue
   prob=np.array([np.searchsorted(v,clock,'right')/4000 for v in w.T])
   gg=g[a,ix]
   if mode=='cap':gg=np.column_stack((gg,np.zeros((B,10))));prob=np.pad(prob,((0,0),(0,10)),constant_values=1)
   opt=np.array([linear_sum_assignment(r*prob,maximize=True)[1] for r in gg])
   order=ix[a,np.minimum(opt,99)]
   order=np.where(opt>=100,-1,order)
   if mode=='cap':
    order=np.where(g[a,order]>0,order,-1)
    order=np.take_along_axis(order,np.argsort(order<0,axis=1,kind='stable'),axis=1)
   limit=np.empty_like(g,dtype=float);limit[a,ix]=clock
   gain=order[a,np.argsort(-np.where(order>=0,g[a,order],-np.inf),axis=1,kind='stable')]
   edf=order[a,np.argsort(np.where(order>=0,limit[a,order],np.inf),axis=1,kind='stable')]
   amb=ix[a,np.argsort(abs(p[a,ix]-z['u']),axis=1,kind='stable')[:,:10]]
   def replay(v,free=False):
    sent=v>=0
    ok=sent&((dur[a,v]*sent).cumsum(1)*(not free)<=limit[a,v])
    delta=(expert[a,v].astype(int)-init[a,v])*ok
    fp=(init&~y).sum(1)+(delta*~y[a,v]).sum(1)
    fn=(~init&y).sum(1)-(delta*y[a,v]).sum(1)
    return (fp+3*fn)*10,fp.sum(),fn.sum(),ok.sum()
   assert np.array_equal(replay(order,True)[0],replay(gain,True)[0])
   for k,v in [('A',order),('G',gain),('E',edf),('U',amb)]:
    if mode=='cap' and k=='U':continue
    cost,fp,fn,on=replay(v)
    if seed==73:
     ref=old.loc[{'A':'posisi2','G':'posisi2_nilai','E':'posisi2_edf','U':'ambigu2'}[k]]
     assert (fp,fn,on)==(ref.fp,ref.fn,ref.ontime),(n,k,fp,fn,on,ref)
     continue
    raw.setdefault(mode+k,[]).append(cost.astype('int16'))
    rows.append([mode,seed,k,(v>=0).sum(),on,fp,fn,100*fp/(~y).sum(),100*(1-fn/y.sum()),cost.mean()])
  if seed%5==0:print(n,seed,time.perf_counter()-start,flush=True)
 df=pd.DataFrame(rows,columns='mode seed method sent on fp fn fpr recall cost'.split())
 df.to_csv(out/f'{n}_sim.csv',index=False)
 np.savez_compressed(out/f'{n}_block.npz',t=t[:,0],**raw)
 print(df.groupby(['mode','method']).mean().round(4))
if __name__=='__main__':run(sys.argv[1])
