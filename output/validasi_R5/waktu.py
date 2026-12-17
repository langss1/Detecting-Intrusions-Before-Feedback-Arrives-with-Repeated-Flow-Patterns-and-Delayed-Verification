import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent
out=p/'hasil';out.mkdir(exist_ok=True)
summary=[];records=[];timings=[]
for n in 'NC':
 c=np.load(p/'input'/f'{n}_clock.npz')
 t=c['t'];y=c['y'];a=np.arange(500)[:,None]
 order=c['order'];gain=np.argsort(-c['gain'],axis=1,kind='stable')
 wait=(t[:,[-1]]-t[a,order])*1000
 assert (wait>=0).all()
 prep=c['prep'];delay=c['delays']
 change=c['init'][a,order]!=c['expert']
 _,ix=np.unique((t[:,0]-t[0,0])//900,return_inverse=True)
 m=ix.max()+1
 W=np.random.default_rng(73).multinomial(m,np.full(m,1/m),size=2000)
 den=W @ np.bincount(ix)
 for k in [0,1]:
  el=prep[:,:,k]+delay[:,:,k].sum(2)
  timings.append([n,k,np.median(el),np.quantile(el,.95)])
 for mode in ['matched','direct']:
  for origin in ['block','flow']:
   for clock in ['pos','10','1000','5000']:
    due=(c['limits'][order] if clock=='pos' else np.full(order.shape,float(clock)))-(wait if origin=='flow' else 0)
    results=[]
    for k,perm in enumerate([np.broadcast_to(np.arange(10),order.shape),gain]):
     s=delay[:,:,k] if mode=='direct' else delay.mean(axis=2)
     base=prep[:,:,k] if mode=='direct' else prep.mean(2)
     times=np.zeros_like(s)
     for trial in [0,1]:
      times[a,trial,perm]=base[:,trial,None]+np.cumsum(s[a,trial,perm],axis=1)
     on=times<=due[:,None,:]
     opportunity=((base[:,:,None]+s<=due[:,None,:]) & (due[:,None,:]<base[:,:,None]+s.sum(2,keepdims=True)))&change[:,None,:]
     pred=np.repeat(c['init'][:,None,:],2,axis=1)
     for trial in [0,1]:
      pred[a,trial,order]=np.where(on[:,trial],c['expert'],pred[a,trial,order])
     fp=(pred&~y[:,None,:]).sum(2);fn=(~pred&y[:,None,:]).sum(2)
     cost=10*(fp+3*fn)
     results.append((cost,on,opportunity,fp,fn))
    A,G=results
    switch=(A[1]!=G[1])&change[:,None,:]
    if mode=='matched':assert not (switch&~A[2]).any()
    diff=(A[0]-G[0]).mean(1)
    l,h=np.quantile((W @ np.bincount(ix,weights=diff))/den,[.025,.975])
    summary.append([n,mode,origin,clock,m,A[0].mean(),G[0].mean(),diff.mean(),l,h,A[1].sum()/2,G[1].sum()/2,A[2].sum()/2,switch.sum()/2])
    for k,z in enumerate(results):
     records.append(pd.DataFrame({'corpus':n,'mode':mode,'origin':origin,'clock':clock,'order':k,'block':np.arange(500),'time':t[:,0]-t[0,0],'J':z[0].mean(1),'timely':z[1].sum(2).mean(1),'fp':z[3].mean(1),'fn':z[4].mean(1)}))
s=pd.DataFrame(summary,columns='corpus mode origin clock windows A G delta lo hi timelyA timelyG possibleA switched'.split())
s.to_csv(out/'clock_summary.csv',index=False)
pd.concat(records).to_csv(out/'clock_blocks.csv.gz',index=False)
pd.DataFrame(timings,columns=['corpus','order','median','p95']).to_csv(out/'runtime.csv',index=False)
print(s.round(4).to_string(index=False))
print(timings)
