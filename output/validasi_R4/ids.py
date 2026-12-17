from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
root=Path(__file__).resolve().parent
b=root.parent/'lanjutan'/'bukti'
old=root.parent/'validasi_R3'/'hasil'
out=root/'hasil';out.mkdir(exist_ok=True)
cal=np.load(b/'kalibrasi.npy')
service=np.load(b/'layanan.npy')
def run(n):
 f=np.load(b/f'{n}_uji_pred.npz');z=np.load(b/f'{n}_uji_pred2.npz')
 B=len(f['y'])//100
 def grid(x):return x[:B*100].reshape(B,100)
 t,y=grid(f['t']),grid(f['y']).astype(bool)
 g=grid(z['gain']);p=grid(z['p'])>=z['u'];q=grid(z['q'])>=z['v']
 a=np.arange(B)[:,None];h=np.linspace(2,8,100)
 gg=np.argsort(-g,axis=1,kind='stable')[:,:10]
 prev=pd.read_csv(b/f'{n}_uji_r7.csv',index_col=0)
 locked=np.load(old/f'{n}_block.npz')
 blocks=[];rows=[]
 for seed in [73]+list(range(101,131)):
  rng=np.random.default_rng(seed)
  dur=rng.choice(service,g.shape)/np.median(cal)
  w=np.sort((rng.choice(cal,(4000,10))/np.median(cal)).cumsum(1),axis=0)
  P=np.array([np.searchsorted(v,h,'right')/4000 for v in w.T])
  aa=np.array([linear_sum_assignment(r*P,maximize=True)[1] for r in g])
  ag=aa[a,np.argsort(-g[a,aa],axis=1,kind='stable')]
  ga=np.array([idx[linear_sum_assignment(P[:,idx]*r[idx],maximize=True)[1]] for idx,r in zip(gg,g)])
  assert np.array_equal(np.sort(gg),np.sort(ga))
  cost=[]
  for k,ix in [('AA',aa),('AG',ag),('GA',ga),('GG',gg)]:
   ok=dur[a,ix].cumsum(1)<=h[ix]
   pred=p.copy();pred[a,ix]=np.where(ok,q[a,ix],p[a,ix])
   fp=(pred&~y).sum(1);fn=(~pred&y).sum(1);j=10*(fp+3*fn)
   if seed==73 and k!='GA':
    ref=prev.loc[dict(AA='posisi2',AG='posisi2_nilai',GG='manfaat2')[k]]
    assert (fp.sum(),fn.sum(),ok.sum())==(ref.fp,ref.fn,ref.ontime)
   if seed!=73 and k.startswith('A'):assert np.array_equal(j,locked['base'+k[1]][seed-101])
   rows.append([seed,k,j.mean(),fp.sum(),fn.sum(),ok.sum()])
   cost.append(j)
  blocks.append(cost)
 pd.DataFrame(rows,columns=['seed','cell','J','fp','fn','on']).to_csv(out/f'{n}_cells.csv',index=False)
 v=np.asarray(blocks,dtype=np.int16)
 np.savez_compressed(out/f'{n}_blocks.npz',J=v,t=t[:,0])
 aa,ag,ga,gg=v[1:].mean(0)
 _,idx=np.unique((t[:,0]-t[0,0])//900,return_inverse=True)
 m=idx.max()+1;size=np.bincount(idx)
 W=np.random.default_rng(73).multinomial(m,np.full(m,1/m),size=2000)
 stats=[]
 for tag,x in [('AA-AG',aa-ag),('GA-GG',ga-gg),('interaction',(aa-ag)-(ga-gg)),('AA-GG',aa-gg)]:
  l,u=np.quantile((W @ np.bincount(idx,weights=x))/(W @ size),[.025,.975])
  stats.append([tag,x.mean(),l,u,m])
 df=pd.DataFrame(stats,columns=['contrast','delta','lo','hi','windows'])
 df.to_csv(out/f'{n}_effect.csv',index=False);print(n,df,flush=True)
 c=np.load(old/f'{n}_uji_clock.npz');a=np.arange(500)[:,None]
 tc=t[c['ids']].astype(float);wait=1000*(tc[:,[-1]]-tc)
 assert np.array_equal(y[c['ids']],c['y'])
 rows=[]
 for order,ix in [('A',np.broadcast_to(np.arange(10),(500,10))),('G',np.argsort(-c['gain'],axis=1,kind='stable'))]:
  ix0=c['order'][a,ix]
  end=wait[a,ix0]+c['prep'][:,None]+c['delay'][a,ix].cumsum(1)
  for threshold in [10,1000,5000]:
   pred=c['init'].copy();ok=end<=threshold
   pred[a,ix0]=np.where(ok,c['expert'][a,ix],pred[a,ix0])
   fp=(pred&~c['y']).sum();fn=(~pred&c['y']).sum()
   rows.append([order,threshold,ok.sum(),fp,fn,(fp+3*fn)/50])
 df=pd.DataFrame(rows,columns=['order','ms','on','fp','fn','J'])
 df.to_csv(out/f'{n}_elapsed.csv',index=False);print(df,flush=True)
if __name__=='__main__':
 for n in 'NC':run(n)

