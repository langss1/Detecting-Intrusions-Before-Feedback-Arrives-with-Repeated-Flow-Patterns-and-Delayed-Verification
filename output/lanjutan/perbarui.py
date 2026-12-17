from latih import *
from scipy.special import logit,expit
def make(n,st):
 b=np.load(o/'raw'/(n+'_base.npz'))
 x=b['x'];y=b['y'];s=b['split'];t=b['t']
 h=np.load(o/'raw'/(n+'_h.npy'),mmap_mode='r')
 rng=np.random.default_rng(41)
 cal=np.flatnonzero(s==1)
 mid=t[cal[len(cal)//2]]
 it=np.flatnonzero((s==0)|((s==1)&(t<mid)))
 iv=cal[t[cal]>=mid];ie=np.flatnonzero(s==(2 if st=='dev' else 3))
 assert max(t[it])<min(t[iv]) and max(t[iv])<min(t[ie])
 sub=np.sort(rng.choice(it,min(400000,len(it)),replace=False))
 kw=dict(max_iter=100,max_leaf_nodes=23,min_samples_leaf=35,l2_regularization=2.,early_stopping=False,random_state=41)
 def extra(i):return np.column_stack([x[i],h[i]])
 def combine(p,q):return expit(.5*logit(p.clip(1e-8,1-1e-8))+.5*logit(q.clip(1e-8,1-1e-8)))
 model=o/'raw'/(n+'_model2.joblib')
 if st=='dev':
  a=H(**kw).fit(x[sub],y[sub]);c=H(**kw).fit(extra(sub),y[sub])
  p=a.predict_proba(x[iv])[:,1];q=c.predict_proba(extra(iv))[:,1]
  def cutoff(v):return max(.25,np.quantile(v[y[iv]==0],.992,method='higher'))
  u=cutoff(p);v=cutoff(q);w=cutoff(combine(p,q))
  delta=((p>=u)!=y[iv])*1-((q>=v)!=y[iv])*1
  gain=G(max_iter=65,max_leaf_nodes=12,min_samples_leaf=150,l2_regularization=5,early_stopping=False,random_state=41).fit(np.column_stack([x[iv],p,abs(p-u)]),delta*(1+2*y[iv]))
  joblib.dump((a,c,gain,u,v,w),model)
  np.savez(o/'raw'/(n+'_cal2.npz'),i=iv,p=p,q=q,y=y[iv])
  print('cal',n,len(sub),sum(y[sub]),len(iv),sum(y[iv]),u,v,w,flush=True)
 else:a,c,gain,u,v,w=joblib.load(model)
 p=a.predict_proba(x[ie])[:,1];q=c.predict_proba(extra(ie))[:,1]
 g=gain.predict(np.column_stack([x[ie],p,abs(p-u)]))
 np.savez_compressed(o/'bukti'/f'{n}_{st}_pred2.npz',p=p,q=q,gain=g,mix=combine(p,q),u=u,v=v,w=w)
 print(st,n,time.perf_counter()-start,time.process_time(),psutil.Process().memory_info().peak_wset,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=3,user_api='openmp'):
  for n in sys.argv[2:]:make(n,sys.argv[1])
