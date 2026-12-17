from deteksi import *
def policies(a):
 base=a['base'];u=a['u'];b=a['b'];f=a['early'];g=base|f;s=u>=60;d=b>=30
 return dict(frozen=base,forest=a['et'],R6=g|(u>=40),noBurst=g|s,noSweep=g|d,noForest=base|s|d,noBase=f|s|d,ties=g|a['tie'],R7=g|s|d)
def analyse():
 rows=[];parts=[];blocks={};groups=dict(old=dev[:5],new=fresh,all=dev[:5]+fresh)
 for n in dev+fresh:
  a=dict(np.load(o/'bukti'/(n+'.npz')));y=a['y'];ids=a['ids'];post=a['post'];v=policies(a)
  for k,r in v.items():rows.append(evalrow(n,k,y,r))
  for i in np.unique(ids[y]):
   u=y&(ids==i)
   parts.append([n,i,u.sum(),(post&u).sum()]+[(u&w).sum() for w in [v['R6'],v['R7'],v['R7']&~post,v['R7']&~v['noBurst']&~post,v['noBurst']&~v['R7']]])
  idx=np.unique(a['window'],return_inverse=True)[1]
  def sums(z):return np.bincount(idx,weights=z.reshape(-1,100).sum(1))
  blocks[n]=np.array([sums(y),sums(~y)]+[sums(y&v[r]) for r in ['R7','R6','frozen','noBurst']]+[sums(~y&v['R7'])]).T
 df=pd.DataFrame(rows,columns='data rule n attacks fp fn fpr recall cost'.split())
 fam=pd.DataFrame(parts,columns='data family attacks after hit6 hit7 hitBefore exclusiveBefore consistency'.split())
 fam.to_csv(o/'family.csv',index=False)
 allrows=[];ci=[];loo=[]
 for key,dates in groups.items():
  rng=np.random.default_rng(73)
  sub=df[df.data.isin(dates)]
  for name,g in sub.groupby('rule'):
   n,p,fp,fn=g[['n','attacks','fp','fn']].sum()
   allrows.append([key,name,n,p,fp,fn,100*fp/(n-p),100*(1-fn/p),1000*(fp+3*fn)/n,g.recall.mean(),100*(p-fn)/(p-fn+fp)])
  def rates(m):
   p,b,h,r,f,z,fp=m.T
   return np.array([100*x/p for x in [h,h-r,h-f,h-z]]+[100*fp/b]).T
  for n in dates:loo.append([key,n,*rates(sum(blocks[j].sum(0) for j in dates if n!=j))])
  m=sum(rng.multinomial(len(blocks[j]),np.ones(len(blocks[j]))/len(blocks[j]),5000)@blocks[j] for j in dates)
  x=rates(m[(m[:,0]>0)&(m[:,1]>0)])
  for col,j in enumerate(['recall','vsR6','vsFrozen','vsNoBurst','fpr']):
   ci.append([key,j,len(x),*np.percentile(x[:,col],[2.5,97.5])])
 pd.DataFrame(ci,columns='group metric draws low high'.split()).to_csv(o/'ci.csv',index=False)
 pd.DataFrame(loo,columns='group omitted recall vsR6 vsFrozen vsNoBurst fpr'.split()).to_csv(o/'loo.csv',index=False)
 ag=pd.DataFrame(allrows,columns=list(df.columns)+['macro','precision'])
 ag.to_csv(o/'summary.csv',index=False);df.to_csv(o/'daily.csv',index=False)
 print(ag[ag.rule.isin(['R7','R6','frozen'])].round(3).to_string(index=False));print(df[df.rule=='R7'].round(3).to_string(index=False))
if __name__=='__main__':analyse()
