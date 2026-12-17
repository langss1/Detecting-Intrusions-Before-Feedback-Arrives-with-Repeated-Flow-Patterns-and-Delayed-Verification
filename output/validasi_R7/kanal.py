from uji9 import *
fresh.extend(['R9','S9'])
def grouped(x):
 keep=(x[:,-2]==0)&(x[:,18]>=0)&(x[:,1]+x[:,2]<=16*(x[:,3]+x[:,4]))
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
def add(n):
 a=pred(n);idx=a['idx'];t=a['t'];y=a['y'];x=get(n)['x']
 t0=time.perf_counter()
 if n in ['N','Nd']:h=np.zeros_like(y)
 else:h=np.concatenate([grouped(x[i:i+300000]) for i in range(0,len(t),300000)])
 c=np.r_[0,np.cumsum(~y[idx],dtype='int64')]
 v=a['seen'][::100]
 safe=(c[v]-c[np.maximum(0,v-8192)]>=32).repeat(100)
 j=h[idx]
 passed=h&reliable(y[idx[j]],a['reveal'][j],t[::100]).repeat(100)
 print(n,round(time.perf_counter()-t0,3),flush=True)
 np.savez_compressed(o/'bukti'/(n+'_7.npz'),h=passed,safe=safe,raw=h)
def final(a,b,c):
 q=a['base'];s=b['s'];f=b['f']&c['safe'];d=b['d'];h=c['h'];r=q|s|f|d|h
 return dict(final=r,noS=q|f|d|h,noF=q|s|d|h,noD=q|s|f|h,noH=q|s|f|d,noGuard=r|b['f'],noAudit=q|(a['u']>=60)|(a['early']&c['safe'])|(a['b']>=30)|c['raw'])
if __name__=='__main__':
 for n in sys.argv[1:] or dev+fresh[:7]:
  if not (o/'bukti'/(n+'_6.npz')).exists():gate(n)
  if not (o/'bukti'/(n+'_7.npz')).exists():add(n)
