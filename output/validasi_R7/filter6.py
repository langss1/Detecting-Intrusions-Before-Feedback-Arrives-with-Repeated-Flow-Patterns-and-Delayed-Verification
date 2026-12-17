from statistik import *
def reliable(y,r,t,mincnt=8,prec=.75):
 m=np.searchsorted(r,t,side='left')
 c=np.r_[0,np.cumsum(y,dtype='int64')]
 k=np.maximum(0,m-64)
 return ((m-k)<mincnt)|(c[m]-c[k]>=prec*(m-k))
def gate(n):
 a=dict(np.load(o/'bukti'/(n+'.npz')));z=pred(n);x=get(n)['x'];t=z['t'];idx=z['idx'];y=a['y']
 tic=time.perf_counter()
 burst=a['b']>=30
 b=burst.copy();sw=a['u']>=60;et=a['early'];base=a['base']
 def accepted(v):
  j=v[idx]
  return v&reliable(y[idx[j]],z['reveal'][j],t[::100]).repeat(100)
 s=accepted(sw);f=accepted(et)
 one=np.zeros_like(b)
 for i in range(0,len(y),500000):
  sl=slice(i,i+500000)
  xx=x[sl];tt=t[sl]
  ok=(xx[:,-2]==(2 if n in ['N','Nd'] else 0))&(xx[:,4]==0)
  key=bins(xx[:,3])*64+bins(xx[:,1])
  one[sl]=(counts(key,ok)>=60)&((tt[99::100]-tt[::100])<=1).repeat(100)
 one=accepted(one)
 def key(ix):
  v=x[ix,-1].astype('int64')
  for j in [3,4,1,2]:v=v*64+bins(x[ix,j])
  return v
 sample=burst[idx];ks=key(idx[sample]);r=z['reveal'][sample];labels=y[idx[sample]]
 hit=np.flatnonzero(burst);k=key(hit)
 order=np.argsort(k,kind='stable')
 for val,cnt in zip(*np.unique(ks,return_counts=True)):
  if cnt<8:continue
  l,h=k[order].searchsorted([val,val+1])
  ix=hit[order[l:h]]
  j=ks==val
  b[ix]=reliable(labels[j],r[j],t[(ix//100)*100])
 print(n,round(time.perf_counter()-tic,3),flush=True)
 np.savez_compressed(o/'bukti'/(n+'_6.npz'),s=s,f=f,d=b,w=one)
def versions(a,b):
 q=a['base'];s=b['s'];f=b['f'];d=b['d'];w=b['w'];r=q|s|f|d|w
 return dict(full=r,withoutS=q|f|d|w,withoutF=q|s|d|w,withoutD=q|s|f|w,withoutW=q|s|f|d,rawS=r|(a['u']>=60),rawF=r|a['early'],rawD=r|(a['b']>=30),noHistory=policies(a)['R7']|w)
if __name__=='__main__':
 rows=[]
 for n in sys.argv[1:] or dev+fresh[1:]+fresh[:1]:
  path=o/'bukti'/(n+'_6.npz')
  if not path.exists():gate(n)
  a=dict(np.load(o/'bukti'/(n+'.npz')))
  for k,v in versions(a,dict(np.load(path))).items():rows.append(evalrow(n,k,a['y'],v))
 df=pd.DataFrame(rows,columns='data rule n attacks fp fn fpr recall cost'.split())
 df.to_csv(o/('round6.csv' if not sys.argv[1:] else 'contrast6.csv'),index=False)
 print(df[df.rule=='full'].round(3).to_string(index=False))
