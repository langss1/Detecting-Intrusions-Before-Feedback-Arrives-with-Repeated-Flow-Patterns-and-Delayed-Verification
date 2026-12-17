from kanal import *
fresh.extend(['T9','U9'])
def extend(n):
 a=pred(n);idx=a['idx'];t=a['t'];y=a['y'];x=get(n)['x']
 t0=time.perf_counter()
 v=a['seen'];safe=np.load(o/'bukti'/(n+'_7.npz'))['safe']
 def signature(ix):
  k=x[ix,-1].astype('int64')*256+x[ix,-2].astype('int64')
  for j in (1,2,3,4):k=64*k+bins(x[ix,j])
  return k
 for i in np.unique(v[~safe&(a['prob'][0]>=30/32)]):
  train=idx[max(0,i-8192):i];g=signature(train)
  keys0,freq=np.unique(g[y[train]],return_counts=True)
  pos=np.setdiff1d(keys0[freq>=8],g[~y[train]])
  if len(pos):
   l,r=v.searchsorted([i,i+1]);safe[l:r]=np.isin(signature(slice(l,r)),pos)
 def audit(h):
  j=h[idx]
  return h&reliable(y[idx[j]],a['reveal'][j],t[::100]).repeat(100)
 h=np.zeros_like(y);u=h.copy()
 for i in range(0,len(t),300000):
  sl=slice(i,i+300000);xx=x[sl];tt=t[sl]
  if n not in ['N','Nd']:h[sl]=several(xx)
  ok=(xx[:,-2]==(0 if n in ['N','Nd'] else 2))&(xx[:,4]==0)
  k=64*bins(xx[:,3])+bins(xx[:,1])
  u[sl]=(counts(k,ok)>=60)&((tt[99::100]-tt[::100])<=1).repeat(100)
 print(n,round(time.perf_counter()-t0,3),flush=True)
 np.savez_compressed(o/'bukti'/(n+'_8.npz'),h=audit(h),u=audit(u),safe=safe,raw=h|u)
def complete(a,b,c,e):
 q=a['base'];s=b['s'];f=b['f']&e['safe'];d=b['d'];h=e['h'];u=e['u'];r=q|s|f|d|h|u
 return dict(best=r,dropS=q|f|d|h|u,dropF=q|s|d|h|u,dropD=q|s|f|h|u,dropH=q|s|f|d|u,dropU=q|s|f|d|h,dropBase=s|f|d|h|u,noLocal=q|s|(b['f']&c['safe'])|d|h|u,free=r|b['f'],unfiltered=q|(a['u']>=60)|(a['early']&e['safe'])|(a['b']>=30)|e['raw'])
def several(x):
 keep=(x[:,3]>=2)&(x[:,-2]==0)&(x[:,18]>=0)&(x[:,1]+x[:,2]<=16*(x[:,3]+x[:,4]))
 key=x[:,18].astype('int64')
 for j in range(11,16):key=2*key+(x[:,j]>0)
 port=x[:,-1].astype('int64')
 z=np.where(keep,65536*key+port,-1).reshape(-1,100)
 perm=np.argsort(z,axis=1,kind='stable')
 g=np.take_along_axis(z,perm,axis=1).ravel()
 mark=np.r_[True,g[1:]!=g[:-1]];mark[::100]=True
 group=g//65536
 start=np.r_[True,group[1:]!=group[:-1]];start[::100]=True
 i=np.flatnonzero(start)
 c=np.add.reduceat(mark.astype('int32'),i)
 out=np.empty(z.shape,np.int32)
 np.put_along_axis(out,perm,np.repeat(c,np.diff(np.r_[i,len(g)])).reshape(z.shape),axis=1)
 return keep&(out.ravel()>=30)

if __name__=='__main__':
 for n in sys.argv[1:] or dev+fresh:
  if not (o/'bukti'/(n+'_6.npz')).exists():gate(n)
  if not (o/'bukti'/(n+'_7.npz')).exists():add(n)
  extend(n)

