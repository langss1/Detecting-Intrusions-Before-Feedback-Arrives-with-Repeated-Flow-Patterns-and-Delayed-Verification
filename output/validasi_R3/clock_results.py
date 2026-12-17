from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'hasil'
rows=[]
for n in 'NC':
 dev=np.load(o/f'{n}_dev_clock.npz')
 z=np.load(o/f'{n}_uji_clock.npz')
 b=np.median(dev['prep']);d=np.median(dev['delay'])
 y=z['y'];a=np.arange(len(y))[:,None]
 h=np.linspace(2,8,100)
 for deadline,h0 in [('cpu',b+d*h),('old',.0044*h)]:
  for k,ix in [('A',np.broadcast_to(np.arange(10),z['order'].shape)),('G',np.argsort(-z['gain'],axis=1,kind='stable'))]:
   order=z['order'][a,ix]
   ends=z['prep'][:,None]+z['delay'][a,ix].cumsum(1)
   on=ends<=h0[order]
   pred=z['init'].copy()
   pred[a,order]=np.where(on,z['expert'][a,ix],pred[a,order])
   fp=(pred&~y).sum();fn=(~pred&y).sum()
   rows.append([n,deadline,k,b,d,h0[0],h0[-1],np.median(ends[:,-1]),np.quantile(ends[:,-1],.95),on.sum(),fp,fn,(fp+3*fn)*1000/y.size])
s=pd.DataFrame(rows,columns='data deadline method prep service low high median p95 on fp fn cost'.split())
print(s.to_string(index=False));s.to_csv(o/'cpu.csv',index=False)
