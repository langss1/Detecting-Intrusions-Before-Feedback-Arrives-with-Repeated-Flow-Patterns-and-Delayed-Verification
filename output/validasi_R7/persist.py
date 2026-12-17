from deteksi import *
def spread(a,n):
 x=a['x']
 ok=(x[:,-2]==(2 if n in ('N','Nd') else 0))&(x[:,3]==1)&(x[:,4]==1)&(x[:,1]+x[:,2]<=128)
 b=np.sort(np.where(ok,x[:,-1],-1).reshape(-1,100),axis=1)
 u=(b[:,0]>=0).astype(int)+(np.diff(b,axis=1)>0).sum(1)
 return (ok*np.repeat(u*(u>=.6*ok.reshape(-1,100).sum(1)),100)).astype('uint8')
def support(k,q):
 v=k.reshape(-1,100)
 h=q.reshape(-1,100)
 idx=h.argmax(1)
 r=np.arange(len(v))
 m=v[r,idx];s=h[r,idx]
 yield 0,q
 for i in range(1,5):
  q=np.minimum(q,np.where(k==np.roll(m,i).repeat(100),np.roll(s,i).repeat(100),0).astype('uint8'))
  q[:i*100]=0
  if i!=3:yield i,q
def choices(a,n,mode=None):
 x=a['x'];t=a['t'];tcp=x[:,-2]==(2 if n in ['N','Nd'] else 0)
 on=((t[99::100]-t[::100])<=1).repeat(100)
 for name,k in keys(x,n).items():
  if name=='port' or (mode and mode!=name):continue
  q=counts(k,tcp).astype('uint8')*on
  for lag,b in support(k,q):yield name,lag,b
def grid():
 rows=[]
 for n in dev:
  a=get(n);z=pred(n);y=z['y'];base=z['base']|(z['prob'][0]>=30/32)
  u=spread(a,n)
  assert np.array_equal(previous(n)[1],base|(u>=40))
  for mode,lag,b in choices(a,n):
   for cut in [10,15,20,30,40]:
    v=base|(b>=cut)
    fn=u[y&~v];tn=u[~y&~v]
    for m in range(40,91,10):
     rows.append([n,f'{mode}_{lag}_{cut}_{m}',len(y),int(y.sum()),int((~y).sum()-(tn<m).sum()),int((fn<m).sum())])
  print(n,flush=True)
 df=pd.DataFrame(rows,columns='data rule n attacks fp fn'.split())
 df['recall']=100*(1-df.fn/df.attacks)
 df['fpr']=100*df.fp/(df.n-df.attacks)
 df['cost']=1000*(df.fp+3*df.fn)/df.n
 df.to_csv(o/'round5.csv',index=False)
 r=df[df.data.isin(dev[:5])].groupby('rule')[['n','attacks','fp','fn']].sum()
 r['recall']=100*(1-r.fn/r.attacks);r['fpr']=100*r.fp/(r.n-r.attacks)
 r['maxfpr']=df[df.data.isin(dev[:7])].groupby('rule').fpr.max()
 for day in dev[5:]:
  j=df[df.data==day].set_index('rule')
  r[day]=j.recall;r[day+'fp']=j.fpr
 r['cost']=df[df.data.isin(dev[:7])].assign(loss=3*df.fn+df.fp).groupby('rule').loss.sum()
 r=r.sort_values(['fn','cost'])
 r.to_csv(o/'result5.csv')
 print(r[(r.maxfpr<=1)&(r.N>=89.68)&(r.C>=84.21)].head(10).round(4).to_string())
 print(r[(r.maxfpr<=1)].sort_values('C',ascending=False).head(3).round(4).to_string())
if __name__=='__main__':grid()
