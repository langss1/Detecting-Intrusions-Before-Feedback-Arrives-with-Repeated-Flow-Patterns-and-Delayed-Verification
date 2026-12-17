from putusan import *
fresh.extend(['X9'])
def norm(n):
 a=pred(n);idx=a['idx'];t=a['t'];y=a['y'];x=get(n)['x']
 tic=time.perf_counter()
 h=np.zeros_like(y)
 for i in range(0,len(t),300000):
  sl=slice(i,i+300000);xx=x[sl];tt=t[sl]
  ok=(xx[:,-2]==(0 if n in ['N','Nd'] else 2))&(xx[:,4]==0)&(xx[:,3]>0)
  k=bins(xx[:,1]/np.maximum(1,xx[:,3]))
  h[sl]=(counts(k,ok)>=60)&((tt[99::100]-tt[::100])<=1).repeat(100)
 j=h[idx];passed=h&reliable(y[idx[j]],a['reveal'][j],t[::100]).repeat(100)
 print(n,round(time.perf_counter()-tic,3),flush=True)
 np.savez_compressed(o/'bukti'/(n+'_10.npz'),trigger=passed,raw=h)
def tenth(v,l):
 for k in ('ns','nf','nd','nh','nu','nx','carry','nlocal','ncheck'):
  v[k+'10']=v[k]|(l['raw'] if k=='ncheck' else l['trigger'])
 v['p10']=v['p9']|l['trigger']
if __name__=='__main__':
 for n in sys.argv[1:] or dev+fresh[:-1]:
  if not (o/'bukti'/(n+'_9.npz')).exists():run(n)
  norm(n)
