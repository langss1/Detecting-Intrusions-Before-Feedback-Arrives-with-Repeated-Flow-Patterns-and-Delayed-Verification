from ukur import *
def batch(n):
 start=time.perf_counter()
 src=np.load(p/'input'/f'{n}_clock.npz')
 dev=np.load(old/f'{n}_dev_clock.npz')
 x=np.load(o/'raw'/f'{n}_base.npz')['x']
 hist=np.load(o/'raw'/f'{n}_h.npy',mmap_mode='r')
 a,c,g,u,v,_=joblib.load(o/'raw'/f'{n}_model2.joblib')
 idx=np.load(o/'bukti'/f'{n}_uji_pred.npz')['idx']
 d=dev['delay'].ravel()
 paths=np.random.default_rng(73).choice(d,(4000,10)).cumsum(1)
 prob=np.array([np.searchsorted(np.sort(col),np.linspace(2,8,100)*np.median(d),'right')/4000 for col in paths.T])
 rng=np.random.default_rng(502)
 finish=np.zeros((500,3,10));seq=np.array([rng.permutation(3) for _ in range(500)])
 for r in range(-10,500):
  j=max(0,r);ix=idx[100*src['ids'][j]+np.arange(100)]
  for policy in seq[j]:
   tic=time.perf_counter_ns()
   m=x[ix];pr=a.predict_proba(m)[:,1]
   gain=g.predict(np.column_stack([m,pr,abs(pr-u)]))
   order=linear_sum_assignment(gain*prob,maximize=True)[1]
   sort=np.argsort(-gain[order],kind='stable') if policy==1 else np.arange(10)
   queue=order[sort]
   if policy==2:
    res=c.predict_proba(np.column_stack([m[queue],hist[ix[queue]]]))[:,1]>=v
    ts=np.repeat(time.perf_counter_ns(),10)
   else:
    ts=[];res=[]
    for i in queue:
     feat=np.concatenate((m[i],hist[ix[i]]))[None,:]
     res.append(c.predict_proba(feat)[0,1]>=v)
     ts.append(time.perf_counter_ns())
   assert np.array_equal(src['order'][j],order) and np.array_equal(src['init'][j],pr>=u)
   assert np.array_equal(src['expert'][j,sort],res)
   if r>=0:finish[j,policy,sort]=(np.asarray(ts)-tic)/1e6
 assert (finish>0).all()
 np.savez_compressed(p/'input'/f'{n}_batch.npz',finish=finish,seq=seq)
 print(n,time.perf_counter()-start,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for n in 'NC':batch(n)
