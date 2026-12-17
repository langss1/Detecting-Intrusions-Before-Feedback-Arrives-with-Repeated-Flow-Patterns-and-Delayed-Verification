from akhir import *
def stats(n,d,seed):
 tag=f'{n}_{d}_{seed}'
 z=dict(np.load(o/(tag+'.npz')))
 sig=dict(np.load(o/(n+'_signal.npz')))
 t=z['t'];y=z['y'];idx=z['idx'];last=z['reveal'];seen=z['seen']
 assert (np.diff(t)>=0).all() and (np.diff(seen)>=0).all()
 assert (np.bincount(idx//100)==2).all()
 assert (t[idx]<last).all()
 assert (last[seen[seen>0]-1]<t[seen>0]).all()
 _,ix=np.unique((t[::100]-t[0])//900,return_inverse=True);ix=ix.repeat(100)
 r=decisions(z,**sig)
 def count(v):return np.bincount(ix,weights=v)
 win=pd.DataFrame({'n':count(np.ones(len(ix))),'attack':count(y)})
 for k,val in r.items():
  win[k+'_fp']=count(val&~y)
  win[k+'_fn']=count(~val&y)
 win['data']=n;win['delay']=d;win['seed']=seed
 win=win.astype({k:int for k in win.columns if k!='data'})
 fam=[]
 for label in np.unique(z['family'][y]):
  a=(z['family']==label)&y
  b=np.flatnonzero(a[idx])
  after=(seen>b[0]) if len(b) else np.zeros(len(y),bool)
  fam.append([n,d,seed,label,a.sum(),(a&after).sum(),(a&r['base']).sum(),(a&r['add']).sum(),(a&after&r['add']).sum()])
 return win,fam
def infer(d,tag,delay,seed):
 rng=np.random.default_rng(73)
 m=[]
 for name,day in d.groupby('data'):
  n=len(day)
  z=day.drop(columns=['data','delay','seed']).to_numpy()
  mult=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
  m.append(mult@z)
 v=pd.DataFrame(sum(m),columns=d.drop(columns=['data','delay','seed']).columns)
 y=v.attack;norm=v.n-y
 comparisons=[]
 for key in ['base','local','localA','sweep','addNS','ET','shuffleA','nobase','veto','add']:
  fp=v[key+'_fp'];fn=v[key+'_fn']
  for metric,value in [('recall',100*(1-fn/y)),('FPR',100*fp/norm),('J',1000*(fp+3*fn)/v.n),('gain',100*(fn-v.add_fn)/y),('costdiff',1000*((v.add_fp-fp)+3*(v.add_fn-fn))/v.n)]:
   low,high=np.nanquantile(value[1:],[.025,.975])
   comparisons.append([tag,delay,seed,key,metric,value[0],low,high,np.isfinite(value[1:]).sum()])
 return comparisons
if __name__=='__main__':
 rows=[];fs=[];ws=[];ci=[]
 for days,tag in [(['C'],'C'),(['N'],'N'),([n+'2' for n in 'EFGHI'],'corrected'),(list('EFGHI'),'literal')]:
  for d,seed in [(300,73),(60,73)]+([] if tag in ['C','N'] else [(300,101),(300,102)]):
   sub=[]
   for n in days:
    w,fam=stats(n,d,seed);fs.extend(fam);sub.append(w)
   w=pd.concat(sub);ws.append(w)
   ci.extend(infer(w,tag,d,seed))
   for name,day in list(w.groupby('data'))+[(tag,w)] if len(days)>1 else [(tag,w)]:
    a=day.sum(numeric_only=True)
    for key in ['base','sweep','addNS','add','ET','shuffleA','nobase','veto','local','localA']:
     fp=a[key+'_fp'];fn=a[key+'_fn'];y=a.attack
     rows.append([name,d,seed,key,a.n,y,fp,fn,100*fp/(a.n-y),100*(1-fn/y),1000*(fp+3*fn)/a.n])
 df=pd.DataFrame(rows,columns='data delay seed rule n attacks FP FN FPR recall J'.split())
 df.to_csv(o/'IDS_all.csv',index=False)
 pd.DataFrame(ci,columns='data delay seed rule metric value lo hi draws'.split()).to_csv(o/'IDS_ci.csv',index=False)
 pd.DataFrame(fs,columns='data delay seed family attacks after baseline hit hit_after'.split()).to_csv(o/'IDS_family.csv',index=False)
 pd.concat(ws).to_csv(o/'IDS_windows.csv',index=False)
 print(df[(df.rule=='add')&(df.seed==73)].round(3).to_string(index=False))
