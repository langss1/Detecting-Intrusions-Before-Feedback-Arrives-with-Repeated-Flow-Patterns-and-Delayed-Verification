from normalisasi import *
def calculate(extra=False):
 groups={'awal':dev[:5],'tambahan':fresh[:5],'semua':dev[:5]+fresh[:5]}
 groups['transfer']=['P9','Q9']
 groups['batas']=['R9','S9']
 groups['uji']=['T9','U9']
 groups['baru']=['V9','W9']
 if extra:groups['ssdp']=['X9']
 rows=[];parts=[];blocks={};ci=[];loo=[];totals=[]
 for n in dev+fresh[:13]+groups.get('ssdp',[]):
  a=dict(np.load(o/'bukti'/(n+'.npz')));b=dict(np.load(o/'bukti'/(n+'_6.npz')))
  v={**policies(a),**versions(a,b),**final(a,b,dict(np.load(o/'bukti'/(n+'_7.npz')))),**complete(a,b,dict(np.load(o/'bukti'/(n+'_7.npz'))),dict(np.load(o/'bukti'/(n+'_8.npz'))))}
  v.update(ninth(n,a,b,*[dict(np.load(o/'bukti'/f'{n}_{k}.npz')) for k in (7,8,9)]))
  tenth(v,dict(np.load(o/'bukti'/(n+'_10.npz'))))
  y=a['y'];post=a['post'];ids=a['ids']
  for k,h in v.items():rows.append(evalrow(n,k,y,h))
  for i in np.unique(ids[y]):
   j=y&(ids==i)
   parts.append([n,i,j.sum(),(j&post).sum(),*[(h&j).sum() for h in [v['R6'],v['R7'],v['p10'],v['p10']&~post,v['p10']&~post&~v['nd10']]]])
  idx=np.unique(a['window'],return_inverse=True)[1]
  def sums(h):return np.bincount(idx,weights=h.reshape(-1,100).sum(1))
  blocks[n]=np.array([sums(y),sums(~y)]+[sums(y&v[k]) for k in ['p10','R6','R7','frozen','nd10','nh10']]+[sums(~y&v[k]) for k in ['p10','R6','R7']]).T
  del a,b,v
 df=pd.DataFrame(rows,columns='data rule n attacks fp fn fpr recall cost'.split())
 df.to_csv(o/'day10.csv',index=False)
 pd.DataFrame(parts,columns='data family attacks after hit6 hit7 hitFinal hitBefore exclusiveBefore'.split()).to_csv(o/'family10.csv',index=False)
 def rates(m):
  p,b,h,r,f,z,d,w,fp,pr,pf=m.T
  return np.array([100*x/p for x in [h,h-r,h-f,h-z,h-d,h-w]]+[100*x/b for x in [fp,fp-pr,fp-pf]]).T
 for key,dates in groups.items():
  rng=np.random.default_rng(73)
  for name,g in df[df.data.isin(dates)].groupby('rule'):
   n,p,fp,fn=g[['n','attacks','fp','fn']].sum()
   totals.append([key,name,n,p,fp,fn,100*fp/(n-p),100*(1-fn/p),1000*(fp+3*fn)/n,g.recall.mean(),100*(p-fn)/(p-fn+fp) if p-fn+fp else np.nan])
  for n in dates if len(dates)>1 else []:loo.append([key,n,*rates(sum(blocks[j].sum(0) for j in dates if n!=j))])
  m=sum(rng.multinomial(len(blocks[j]),np.ones(len(blocks[j]))/len(blocks[j]),5000)@blocks[j] for j in dates)
  x=rates(m[(m[:,0]>0)&(m[:,1]>0)])
  metric=['recall','vsR6','vsR7','vsFrozen','vsNoD','vsNoH','fpr','dFpr6','dFpr7']
  for col,j in enumerate(metric):ci.append([key,j,len(x),*np.percentile(x[:,col],[2.5,97.5])])
 pd.DataFrame(ci,columns='group metric draws low high'.split()).to_csv(o/'ci10.csv',index=False)
 pd.DataFrame(loo,columns=['group','omitted']+metric).to_csv(o/'loo10.csv',index=False)
 ag=pd.DataFrame(totals,columns=list(df.columns)+['macro','precision'])
 ag.to_csv(o/'summary10.csv',index=False)
 print(ag[ag.rule.isin(['p10','R6','R7'])].round(3).to_string(index=False))
if __name__=='__main__':calculate('transfer' in sys.argv)

