import time,sys,psutil,joblib
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as H,HistGradientBoostingRegressor as G
from threadpoolctl import threadpool_limits
o=Path(__file__).parent
start=time.perf_counter()
def train(n):
 b=np.load(o/'raw'/(n+'_base.npz'))
 x=b['x'];y=b['y'];s=b['split']
 h=np.load(o/'raw'/(n+'_h.npy'))
 rng=np.random.default_rng(41)
 it=np.flatnonzero(s==0);iv=np.flatnonzero(s==1)
 sub=np.sort(rng.choice(it,min(400000,len(it)),replace=False))
 kw=dict(max_iter=100,max_leaf_nodes=23,min_samples_leaf=35,l2_regularization=2.,early_stopping=False,random_state=41)
 def extra(i):return np.column_stack([x[i],h[i]])
 a=H(**kw).fit(x[sub],y[sub])
 c=H(**kw).fit(extra(sub),y[sub])
 p=a.predict_proba(x[iv])[:,1];q=c.predict_proba(extra(iv))[:,1]
 delta=((p>=.25)!=y[iv])*1-((q>=.25)!=y[iv])*1
 gain=G(max_iter=65,max_leaf_nodes=12,min_samples_leaf=150,l2_regularization=5,early_stopping=False,random_state=41).fit(np.column_stack([x[iv],p,abs(p-.25)]),delta*(1+2*y[iv]))
 joblib.dump((a,c,gain),o/'raw'/(n+'_model.joblib'))
 np.savez(o/'raw'/(n+'_cal.npz'),i=iv,p=p,q=q,y=y[iv])
 print(n,len(sub),len(iv),sum(y[sub]),np.quantile(p,[0,.5,.99,1]),np.bincount(delta+1),time.perf_counter()-start,time.process_time(),psutil.Process().memory_info().peak_wset,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=3,user_api='openmp'):
  for n in sys.argv[1:]:train(n)
