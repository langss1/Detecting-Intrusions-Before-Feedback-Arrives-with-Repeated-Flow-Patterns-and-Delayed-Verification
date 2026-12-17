from saring import *
fresh.extend(['V9','W9'])
def ninth(n,a,b,c,e,j):
 x=a['base'] if n in dev[5:] else np.zeros_like(a['base'])
 s=b['s'];f=b['f']&e['safe'];d=b['d'];h=j['h'];u=e['u']
 v=x|s|f|d|h|u
 return dict(p9=v,ns=x|f|d|h|u,nf=x|s|d|h|u,nd=x|s|f|h|u,nh=x|s|f|d|u,nu=x|s|f|d|h,nx=s|f|d|h|u,carry=v|a['base'],nlocal=x|s|(b['f']&c['safe'])|d|h|u,ncheck=x|(a['u']>=60)|(a['early']&e['safe'])|(a['b']>=30)|j['raw']|j['udp'])
def run(n):
 if not (o/'bukti'/(n+'_6.npz')).exists():gate(n)
 if not (o/'bukti'/(n+'_7.npz')).exists():add(n)
 if not (o/'bukti'/(n+'_8.npz')).exists():extend(n)
 a=pred(n);idx=a['idx'];t=a['t'];y=a['y'];x=get(n)['x']
 tic=time.perf_counter()
 h=np.zeros_like(y);u=h.copy()
 for i in range(0,len(t),300000):
  sl=slice(i,i+300000);xx=x[sl];tt=t[sl]
  if n not in ['N','Nd']:h[sl]=wide(xx)
  ok=(xx[:,-2]==(0 if n in ['N','Nd'] else 2))&(xx[:,4]==0)
  k=64*bins(xx[:,3])+bins(xx[:,1])
  u[sl]=(counts(k,ok)>=60)&((tt[99::100]-tt[::100])<=1).repeat(100)
 j=h[idx]
 passed=h&reliable(y[idx[j]],a['reveal'][j],t[::100]).repeat(100)
 print(n,round(time.perf_counter()-tic,3),flush=True)
 np.savez_compressed(o/'bukti'/(n+'_9.npz'),h=passed,raw=h,udp=u)
def wide(x):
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
 return keep&(out.ravel()>=60)


if __name__=='__main__':
 for n in sys.argv[1:] or dev+fresh[:11]:run(n)
