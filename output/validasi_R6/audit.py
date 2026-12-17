import numpy as np,pandas as pd
from pathlib import Path
o=Path(__file__).resolve().parent/'hasil'
a=pd.read_csv(o/'IDS_all.csv')
z=pd.read_csv(o/'IDS_windows.csv')
f=pd.read_csv(o/'IDS_family.csv')
assert np.allclose(a.recall,100*(1-a.FN/a.attacks)) and np.allclose(a.FPR,100*a.FP/(a.n-a.attacks)) and np.allclose(a.J,1000*(a.FP+3*a.FN)/a.n)
for g,day in z.groupby(['data','delay','seed']):
 n,t,s=g
 b=a[(a.data==n)&(a.delay==t)&(a.seed==s)]
 assert len(b)==10
 q=f[(f.data==n)&(f.delay==t)&(f.seed==s)]
 assert q.attacks.sum()==day.attack.sum() and q.hit.sum()==day.attack.sum()-day.add_fn.sum()
 assert (day.add_fp>=day.base_fp).all() and (day.add_fn<=day.base_fn).all()
 for row in b.itertuples():
  assert (day[row.rule+'_fp'].sum(),day[row.rule+'_fn'].sum())==(row.FP,row.FN)
print('All day, family and block totals verified')
days=[x+'2' for x in 'EFGHI']
a=a[a.data.isin(days)&(a.seed==73)]
z=z[z.data.isin(days)&(z.seed==73)]
f=f[f.data.isin(days)&(f.seed==73)]
def calc(v):
 return np.array([100*v[1]/v[0],100*v[2]/v[0],100*(v[1]-v[2])/v[0]])
tot=[]
rng=np.random.default_rng(73)
for n in days:
 d=z[z.data==n]
 x=d[d.delay==300];y=d[d.delay==60]
 assert np.array_equal(x.attack.to_numpy(),y.attack.to_numpy())
 mat=np.stack([x.attack,x.add_fn,y.add_fn],axis=1)
 W=rng.multinomial(len(mat),np.full(len(mat),1/len(mat)),size=2000)
 tot.append(W@mat)
 print(n,'clusters',len(mat),'positive',sum(x.attack>0))
ci=np.quantile(calc(sum(tot).T)[2],[.025,.975])
print('Short vs long',ci)
res=[]
for d in [300,60]:
 h=f[f.delay==d].sum(numeric_only=True)
 ds=a[(a.delay==d)&(a.rule=='add')]
 k=ds.attacks.sum()-ds.FN.sum()
 res.append([d,ds.recall.mean(),ds.FPR.mean(),100*k/(k+ds.FP.sum()),h.attacks-h.after,h.hit-h.hit_after,h.after,h.hit_after,100*h.hit_after/h.after,100*(h.attacks-h.after-h.hit+h.hit_after)/(h.attacks-h.hit),*ci])
out=pd.DataFrame(res,columns='delay macro_recall macro_fpr precision pre hit_pre post hit_post recall_post pre_miss_fraction delta_lo delta_hi'.split())
out.to_csv(o/'audit.csv',index=False)
print(out.round(4).to_string(index=False))
