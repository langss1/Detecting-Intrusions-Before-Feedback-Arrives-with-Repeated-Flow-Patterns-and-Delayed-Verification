from arus import *
def mask(x,n,ix=None):
 ok=(x[:,-2]==(2 if n[0]=='N' else 0))&(x[:,3]==1)&(x[:,4]==1)&(x[:,1]+x[:,2]<=128)
 if ix is None:ix=np.arange(len(x))
 a=np.where(ok[ix],x[ix,-1],-1).reshape(-1,100)
 b=np.sort(a,axis=1)
 count=(a>=0).sum(1)
 u=(b[:,0]>=0).astype(int)+(np.diff(b,axis=1)>0).sum(1)
 return ok&np.repeat((u>=40)&(u>=.6*count),100)[ix.argsort()]
def decisions(z,s,sh):
 v=z['base'];q,h=z['prob'];f=q>=30/32;reject=(q==0)&(z['seen']>=512)
 g=v&~reject
 return {'base':v,'ET':np.where(np.isnan(q),v,q>=.5),'sweep':v|s,'add':v|f|s,'veto':g|f|s,'novote':g|s,'nosweep':g|f,'addNS':v|f,'nobase':f|s,'shuffleV':g|f|sh,'shuffleA':v|f|sh,'local':z['local'],'localA':z['local']|s|f,'localV':(z['local']&~reject)|s|f}
def eval3(n,d=300,seed=73):
 tag=f'{n}_{d}_{seed}'
 z=dict(np.load(o/(tag+'.npz')))
 x=np.load(p/'input'/f'{n}.npz')['x']
 s=mask(x,n);t=z['t'];sh=mask(x,n,np.lexsort((np.random.default_rng(73).random(len(t)),t)))
 np.savez_compressed(o/(n+'_signal.npz'),s=s,sh=sh)
 a=[];y=z['y'];r=decisions(z,s,sh)
 for name,v in r.items():
  fn=(~v&y).sum();fp=(v&~y).sum()
  a.append([n,d,seed,name,len(y),y.sum(),fp,fn,100*fp/(~y).sum(),100*(1-fn/y.sum()),1000*(fp+3*fn)/len(y)])
 return pd.DataFrame(a,columns='data delay seed rule n attack fp fn FPR recall J'.split())
if __name__=='__main__':
 df=pd.concat([eval3(n,300,41 if n.endswith('d') else 73) for n in ['C','N','Cd','Nd']])
 df.to_csv(o/'r3.csv',index=False)
 print(df[df.rule.isin(['base','add','veto','shuffleV','sweep'])].round(3).to_string(index=False))
