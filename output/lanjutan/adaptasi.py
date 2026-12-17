import numpy as np,joblib
from scipy.special import logit
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor as G
o=Path(__file__).parent
def adapt(n,st,rnd,z,b,test,top,assignment,prob,initial,p,q,g,u,v):
 cutoff=(u+.25)/2
 f=o/'bukti'/f'{n}_{st}_g3.npy'
 if not f.exists():
  model=o/'raw'/(n+'_gain3.joblib')
  x=np.load(o/'raw'/(n+'_base.npz'))['x']
  if st=='dev':
   cal=np.load(o/'raw'/(n+'_cal2.npz'));a=cal['p'];y=cal['y']
   diff=(((a>=cutoff)!=y)*1-((cal['q']>=.25)!=y)*1)*(1+2*y)
   reg=G(max_iter=65,max_leaf_nodes=12,min_samples_leaf=150,l2_regularization=5,early_stopping=False,random_state=41).fit(np.column_stack([x[cal['i']],a,abs(a-cutoff)]),diff)
   joblib.dump(reg,model)
  else:reg=joblib.load(model)
  score=reg.predict(np.column_stack([x[b['idx'][:p.size]],p.ravel(),abs(p.ravel()-cutoff)])).reshape(p.shape)
  np.save(f,score)
 score=np.load(f)
 initial[:]=p>=cutoff
 v3=top(-abs(p-cutoff))
 z3=np.exp(-abs(logit(p.clip(1e-8,1-1e-8))-logit(cutoff)))
 pos=assignment(score);zz=assignment(z3);ii=np.arange(len(pos))[:,None]
 for name,order in [('awal3',v3[:,:0]),('ambigu3',v3),('nilai3',top(score)),('posisi3',pos),('posisi3_edf',np.sort(pos)),('posisi3_nilai',pos[ii,np.argsort(-score[ii,pos],kind='stable')]),('jarak3',zz),('jarak3_edf',np.sort(zz)),('jarak3_nilai',zz[ii,np.argsort(-z3[ii,zz],kind='stable')])]:
  test(name,order,True,q)
 test('tanpa_jeda3',pos,False,q)
 if rnd>=4:
  from lanjutan import tambahan4
  tambahan4(n,st,rnd,z,b,test,top,assignment,prob,initial,p,q,score,cutoff)
