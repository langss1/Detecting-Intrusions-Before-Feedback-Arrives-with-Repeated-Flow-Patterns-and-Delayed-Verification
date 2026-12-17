from persist import *
def emit(n):
 a=get(n);z=pred(n);t=a['t'];y=z['y']
 assert np.array_equal(y,a['y']) and np.array_equal(z['t'],t) and np.all(np.diff(t)>=0)
 assert np.array_equal(z['reveal'],t[99::100].repeat(2)+300+(1 if n in ['N','Nd'] else 60))
 used=z['seen'][::100]
 assert np.all(z['reveal'][used[used>0]-1]<t[::100][used>0])
 def instant(a):
  if len(a['x'])>500000:
   return tuple(map(np.concatenate,zip(*(instant({k:a[k][i:i+500000] for k in ['x','t']}) for i in range(0,len(a['x']),500000)))))
  u=spread(a,n)
  _,_,b=next(choices(a,n,'size'))
  return u,b
 tic=time.perf_counter()
 u,b=instant(a)
 print(n,len(y),round(time.perf_counter()-tic,3),flush=True)
 assert np.array_equal(np.load((o if n in fresh else old/'hasil')/(n+'_signal.npz'))['s'],u>=40)
 ix=np.lexsort((np.random.default_rng(73).random(len(t)),t))
 sh,v=instant(dict(x=a['x'][ix],t=t))
 tie=np.zeros(len(y),bool);tie[ix]=(sh>=60)|(v>=30)
 ids=z['family'];post=np.zeros(len(y),bool)
 for f in np.unique(ids[y]):
  seen=np.flatnonzero(ids[z['idx']]==f)
  if len(seen):post|=(ids==f)&(z['seen']>seen[0])
 bdir=o/'bukti';bdir.mkdir(exist_ok=True)
 hist=z['prob'][0]
 np.savez_compressed(bdir/(n+'.npz'),y=y,base=z['base'],early=hist>=30/32,et=np.where(np.isnan(hist),z['base'],hist>=.5),u=u,b=b,tie=tie,post=post,ids=ids.astype('int16'),window=(t[99::100]//900).astype('int32'))
if __name__=='__main__':
 for n in sys.argv[1:] or dev+fresh[1:]+fresh[:1]:emit(n)

