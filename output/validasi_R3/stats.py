from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'hasil'
rows=[]
for n in 'NC':
 d=np.load(o/f'{n}_block.npz')
 df=pd.read_csv(o/f'{n}_sim.csv')
 t=d['t']
 for seconds in [900,300]:
  group=(t-t.min())//seconds
  _,ix=np.unique(group,return_inverse=True)
  m=len(np.unique(ix))
  sz=np.bincount(ix)
  rng=np.random.default_rng(73)
  w=rng.multinomial(m,np.ones(m)/m,size=2000)
  flips=rng.choice([-1,1],size=(9999,m))
  for mode in df['mode'].unique():
   for ref in 'GEU':
    if mode+ref not in d.files:continue
    a=d[mode+'A'].astype(float)-d[mode+ref]
    mu=a.mean(0)
    v=np.bincount(ix,weights=mu)
    delta=v.sum()/len(t)
    l,h=np.quantile((w@v)/(w@sz),[.025,.975])
    p=(1+sum(abs(flips@v)>=abs(v.sum())-1e-9))/10000
    sub=df[df['mode']==mode].set_index('method')
    add=sub.loc['A','on'].mean()-sub.loc[ref,'on'].mean()
    assert np.isclose(delta,sub.loc['A','cost'].mean()-sub.loc[ref,'cost'].mean())
    rows.append([n,seconds,mode,ref,m,delta,l,h,p,add,(a.mean(1)<0).sum(),a.mean(1).min(),a.mean(1).max()])
r=pd.DataFrame(rows,columns='data sec mode ref windows delta lo hi p extra faster min max'.split())
idx=r[(r.sec==900)&(r.ref=='G')&r['mode'].isin(['base','shuffle'])].p.sort_values().index
r.loc[idx,'holm']=np.minimum(1,np.maximum.accumulate(r.p[idx].values*np.arange(4,0,-1)))
r.to_csv(o/'IDS_stats.csv',index=False)
print(r[(r.sec==900)&(r.ref=='G')].round(5).to_string(index=False))
print(r[(r.sec==900)&(r.ref!='G')&(r['mode'].isin(['base','shuffle']))].round(4).to_string(index=False))
