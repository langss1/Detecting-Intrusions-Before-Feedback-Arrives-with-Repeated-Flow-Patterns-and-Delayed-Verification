import numpy as np,pandas as pd,sys
from pathlib import Path
o=Path(__file__).parent/'bukti'
def analyze(n,st,r):
 df=pd.read_csv(o/f'{n}_{st}_r{r}_blok.csv.gz')
 tab=pd.read_csv(o/f'{n}_{st}_r{r}.csv',index_col='policy')
 vals=df.pivot(index='block',columns='policy',values='cost')
 t=df.loc[df.policy=='awal','t'].values
 intervals=[]
 for length in [300,900]:
  groups=(t-t.min())//length
  timecost=vals.groupby(groups).sum()
  sizes=vals.groupby(groups).size().values
  m=len(sizes)
  rng=np.random.default_rng(73)
  w=rng.multinomial(m,np.ones(m)/m,size=2000)
  s=rng.choice([-1,1],size=(9999,m))
  w=w.astype(float);s=s.astype(float)
  A=w@timecost.values
  D=s@timecost.values
  den=w@sizes
  results=[]
  for k in vals:
   for ref in vals:
    if k==ref:continue
    left=vals.columns.get_loc(k);right=vals.columns.get_loc(ref)
    diff=timecost[k].values-timecost[ref].values
    a,b=np.quantile((A[:,left]-A[:,right])/den,[.025,.975])
    pv=(1+np.sum(np.abs(D[:,left]-D[:,right])>=abs(diff.sum())-1e-9))/10000
    results.append(dict(seconds=length,groups=m,method=k,ref=ref,delta=diff.sum()/sum(sizes),lo=a,hi=b,p=pv,better=(diff<0).sum(),worse=(diff>0).sum()))
  intervals.append(pd.DataFrame(results))
  timecost.div(sizes,axis=0).to_csv(o/f'{n}_{st}_waktu{length}.csv')
 pd.concat(intervals).to_csv(o/f'{n}_{st}_stat.csv',index=False)
if __name__=='__main__':
 for n in 'NC':analyze(n,sys.argv[1],int(sys.argv[2]))

