import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[];stats=[];blocks=[]
for n in 'NC':
 c=np.load(p/'input'/f'{n}_clock.npz')
 f=np.load(p/'input'/f'{n}_batch.npz')['finish']
 t=c['t'];y=c['y'];a=np.arange(500)[:,None];order=c['order']
 wait=(t[:,[-1]]-t[a,order])*1000
 _,ix=np.unique((t[:,0]-t[0,0])//900,return_inverse=True)
 m=ix.max()+1
 W=np.random.default_rng(73).multinomial(m,np.full(m,1/m),size=2000)
 den=W @ np.bincount(ix)
 for origin in ['block','flow']:
  for lim in [10,1000,5000]:
   costs={}
   for k,method in enumerate(['A','G','B']):
    ready=f[:,k]+(wait if origin=='flow' else 0)
    on=ready<=lim
    pred=c['init'].copy()
    pred[a,order]=np.where(on,c['expert'],pred[a,order])
    fp=(pred&~y).sum(1);fn=(~pred&y).sum(1)
    cost=10*(fp+3*fn);costs[method]=cost
    med,p95=np.quantile(f[:,k].max(1),[.5,.95])
    rows.append([n,origin,lim,method,med,p95,on.sum(),fp.sum(),fn.sum(),cost.mean(),100*fp.sum()/(~y).sum(),100*(1-fn.sum()/y.sum())])
    blocks.append(pd.DataFrame(dict(dataset=n,origin=origin,limit=lim,method=method,block=c['ids'],fp=fp,fn=fn,J=cost,on=on.sum(1))))
   for tag,ref in [('B','G'),('B','A'),('A','G')]:
    diff=costs[tag]-costs[ref]
    l,h=np.quantile((W @ np.bincount(ix,weights=diff))/den,[.0125,.9875])
    stats.append([n,origin,lim,tag,ref,diff.mean(),l,h,m])
df=pd.DataFrame(rows,columns='dataset origin limit method median p95 on fp fn J fpr recall'.split())
s=pd.DataFrame(stats,columns='dataset origin limit method ref delta lo hi windows'.split())
pd.concat(blocks).to_csv(p/'hasil/batch_blocks.csv.gz',index=False)
df.to_csv(p/'hasil/batch_cost.csv',index=False)
s.to_csv(p/'hasil/batch_effect.csv',index=False)
print(df[df.limit==10].round(4).to_string(index=False));print(s[s.limit==10].round(4).to_string(index=False))
