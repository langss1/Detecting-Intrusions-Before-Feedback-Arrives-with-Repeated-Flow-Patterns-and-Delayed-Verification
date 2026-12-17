from latih import *
from sklearn.ensemble import ExtraTreesClassifier
def proba(n,st):
 b=np.load(o/'raw'/(n+'_base.npz'))
 x=b['x'];y=b['y'];s=b['split'];t=b['t']
 z=np.load(o/'raw'/f'{n}_fast.npy',mmap_mode='r')
 rng=np.random.default_rng(41)
 cal=np.flatnonzero(s==1);mid=t[cal[len(cal)//2]]
 it=np.flatnonzero((s==0)|((s==1)&(t<mid)));iv=cal[t[cal]>=mid];ie=np.flatnonzero(s==(2 if st=='dev' else 3))
 sub=np.sort(rng.choice(it,min(400000,len(it)),replace=False))
 def base(i):return np.column_stack([x[i],z[i]])
 model=o/'raw'/f'{n}_model5.joblib'
 if st=='dev':
  a=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=2,max_features='sqrt',n_jobs=3,random_state=41).fit(base(sub),y[sub])
  c=np.load(o/'raw'/f'{n}_cal4.npz')
  p=a.predict_proba(base(iv))[:,1];q=c['q']
  diff=(((p>=.5)!=y[iv])*1-((q>=.25)!=y[iv])*1)*(1+2*y[iv])
  gain=G(max_iter=65,max_leaf_nodes=12,min_samples_leaf=150,l2_regularization=5,early_stopping=False,random_state=41).fit(np.column_stack([base(iv),p,abs(p-.5)]),diff)
  joblib.dump((a,gain),model)
  np.savez(o/'raw'/(n+'_cal5.npz'),i=iv,p=p,q=q,y=y[iv])
 else:a,gain=joblib.load(model)
 p=a.predict_proba(base(ie))[:,1]
 g=gain.predict(np.column_stack([base(ie),p,abs(p-.5)]))
 np.savez_compressed(o/'bukti'/f'{n}_{st}_pred5.npz',p=p,g=g)
 print('fit5',n,time.perf_counter()-start,time.process_time(),psutil.Process().memory_info().peak_wset,flush=True)
def lanjut(n,st,rnd,z,b,test,top,assignment,prob,initial,p,q,g):
 a=np.load(o/'bukti'/f'{n}_{st}_pred5.npz')
 u,v=[a[k][:p.size].reshape(p.shape) for k in ('p','g')]
 ii=np.arange(len(p))[:,None]
 for label,pr in [('5',u),('rata5',(p+u)/2)]:
  initial[:]=pr>=.5
  amb=top(-abs(pr-.5));zz=assignment(np.minimum(pr,1-pr))
  test('awal'+label,amb[:,:0],True,q)
  test('ambigu'+label,amb,True,q)
  test('jarak'+label,zz,True,q)
  test('edf'+label,np.sort(zz),True,q)
  test('urut'+label,zz[ii,np.argsort(abs(pr[ii,zz]-.5),kind='stable')],True,q)
 initial[:]=u>=.5
 pos=assignment(v)
 test('nilai5',top(v),True,q)
 test('posisi5',pos,True,q)
 test('posisi5_edf',np.sort(pos),True,q)
 test('posisi5_nilai',pos[ii,np.argsort(-v[ii,pos],kind='stable')],True,q)
 test('tanpa_jeda5',pos,False,q)
 initial[:]=u>=.25
 test('longgar5',top(-abs(u-.25)),True,q)
 if rnd>=6:
  from umpan import respons
  respons(n,st,rnd,b,test,top,assignment,initial,p,q,u)
if __name__=='__main__':
 with threadpool_limits(limits=3,user_api='openmp'):
  for n in sys.argv[2:]:proba(n,sys.argv[1])
