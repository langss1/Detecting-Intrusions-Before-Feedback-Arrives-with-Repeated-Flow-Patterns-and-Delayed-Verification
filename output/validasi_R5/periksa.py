from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
o=p/'hasil'
clk=pd.read_csv(o/'clock_summary.csv')
v=clk[(clk.origin=='flow')&clk.clock.isin(['1000','5000'])]
assert len(v)==8 and not v.delta.any() and not v.switched.any()
assert not v[v['mode']=='matched'].possibleA.any()
rows=[]
for n in 'NC':
 c=np.load(p/'input'/f'{n}_clock.npz')
 t=c['t'];order=c['order'];a=np.arange(500)[:,None]
 f=np.load(p/'input'/f'{n}_batch.npz')
 assert np.array_equal(np.sort(f['seq'],axis=1),np.tile(np.arange(3),(500,1)))
 end=f['finish'];assert (end>0).all() and (np.ptp(end[:,2],axis=1)==0).all()
 wait=(t[:,[-1]]-t[a,order])*1000
 assert wait.min()>=0
 stats=pd.read_csv(o/'batch_cost.csv')
 for r in stats[stats.dataset==n].itertuples():
  k='AGB'.index(r.method)
  due=end[:,k]+(wait if r.origin=='flow' else 0)<=r.limit
  final=c['init'].copy()
  final[a,order]=np.where(due,c['expert'],final[a,order])
  fp=np.sum(final&~c['y']);fn=np.sum(~final&c['y'])
  assert (r.on,r.fp,r.fn)==(due.sum(),fp,fn) and np.isclose(r.J,(fp+3*fn)/50)
  assert np.allclose(np.quantile(end[:,k].max(1),[.5,.95]),[r.median,r.p95])
 # Deskripsi tambahan. Ambil ulang jendela lengkap dan jaga pasangan waktu blok.
 _,ix=np.unique((t[:,0]-t[0,0])//900,return_inverse=True)
 m=ix.max()+1
 g=end[:,1].max(1);joint=end[:,2].max(1)
 w=np.random.default_rng(73).multinomial(m,np.full(m,1/m),size=2000)
 ratios=[]
 for weights in w:
  ids=np.repeat(np.arange(len(ix)),weights[ix])
  ratios.append(np.median(g[ids])/np.median(joint[ids]))
 l,h=np.quantile(ratios,[.0125,.9875])
 rows.append([n,m,np.median(g)/np.median(joint),l,h,int((joint<g).sum())])
 print(n,'Durasi dan biaya cocok.',rows[-1])
pd.DataFrame(rows,columns=['dataset','windows','G_over_B','lo','hi','faster_blocks']).to_csv(o/'rasio_waktu.csv',index=False)
