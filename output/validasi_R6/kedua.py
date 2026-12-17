from arus import *
def spread(x,n,ix=None):
 ok=(x[:,-2]==(2 if n[0]=='N' else 0))&(x[:,3]>=1)&(x[:,3]<=2)&(x[:,4]<=2)&(x[:,1]+x[:,2]<=128)
 if ix is None:ix=np.arange(len(x))
 a=np.where(ok[ix],x[ix,-1],-1).reshape(-1,100)
 b=np.sort(a,axis=1)
 count=(a>=0).sum(1)
 u=(b[:,0]>=0).astype(int)+(np.diff(b,axis=1)>0).sum(1)
 return ok&np.repeat((u>=40)&(u>=.6*count),100)[ix.argsort()]
def detect(n,tag):
 x=np.load(p/'input'/f'{n}.npz')['x']
 z=dict(np.load(o/(tag+'.npz')))
 t=z['t'];v=z['base'];q,h=z['prob'];y=z['y']
 s=spread(x,n)
 ix=np.lexsort((np.random.default_rng(73).random(len(t)),t))
 u=spread(x,n,ix)
 rules={'base':v,'sweep':v|s}
 for k in [28,30]:
  a=q>=k/32
  rules.update({str(k)+r:val for r,val in {'full':v|a|s,'minusS':v|a,'shuffle':v|a|u,'noprior':a|s,'noport':v|(h>=k/32)|s}.items() if r!='noport' or np.isfinite(h).any()})
 res=[]
 for key,a in rules.items():
  fp=(a&~y).sum();fn=(~a&y).sum()
  res.append([n,key,fp,fn,100*fp/(~y).sum(),100*(1-fn/y.sum()),1000*(fp+3*fn)/len(a)])
 return pd.DataFrame(res,columns='dataset method FP FN FPR recall J'.split())
if __name__=='__main__':
 df=pd.concat([detect(n,n+('_300_41' if n.endswith('d') else '_300_73')) for n in ['C','N','Cd','Nd']])
 df.to_csv(o/'kedua.csv',index=False)
 print(df[df.method.isin(['28full','30full','30minusS','30shuffle','sweep'])].round(3).to_string(index=False))
