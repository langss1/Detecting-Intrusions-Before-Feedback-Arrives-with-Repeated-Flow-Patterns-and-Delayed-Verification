from pathlib import Path
import numpy as np,pandas as pd,time,sqlite3,joblib
from threadpoolctl import threadpool_limits
from scipy.optimize import linear_sum_assignment
o=Path(__file__).parent
rows=[]
def measure(n):
 x=np.load(o/'raw'/(n+'_base.npz'))['x']
 h=np.load(o/'raw'/(n+'_h.npy'),mmap_mode='r')
 a,c,g,u,v,w=joblib.load(o/'raw'/(n+'_model2.joblib'))
 z=np.load(o/'bukti'/f'{n}_dev_pred.npz')
 ix=z['idx'][:11000].reshape(-1,100)
 db=sqlite3.connect(':memory:')
 db.execute('create table h (id integer primary key,'+','.join(f'h{j}' for j in range(h.shape[1]))+')')
 db.executemany('insert into h values('+','.join(['?']*(1+h.shape[1]))+')',((int(j),*map(float,h[j])) for j in ix.ravel()))
 times=np.load(o/'bukti/kalibrasi.npy')
 rng=np.random.default_rng(41)
 rng.choice(np.load(o/'bukti/layanan.npy'),(len(z['idx'])//100,100))
 w=(rng.choice(times,(4000,10))/np.median(times)).cumsum(1)
 prob=np.stack([np.searchsorted(np.sort(w[:,k]),np.linspace(2,8,100),side='right')/len(w) for k in range(10)])
 for k,ids in enumerate(ix):
  start=time.perf_counter_ns()
  m=x[ids];p=a.predict_proba(m)[:,1]
  t1=time.perf_counter_ns()
  gain=g.predict(np.column_stack([m,p,abs(p-u)]))
  order=linear_sum_assignment(gain*prob,maximize=True)[1]
  t2=time.perf_counter_ns()
  context=np.array([db.execute('select * from h where id=?',(int(j),)).fetchone()[1:] for j in ids[order]])
  t3=time.perf_counter_ns()
  pred=p>=u
  pred[order]=c.predict_proba(np.column_stack([m[order],context]))[:,1]>=v
  end=time.perf_counter_ns()
  if k>=10:rows.append(dict(n=n,batch=k-10,awal=(t1-start)/1e6,perute=(t2-t1)/1e6,riwayat=(t3-t2)/1e6,pakar=(end-t3)/1e6,total=(end-start)/1e6))
 db.close()
with threadpool_limits(limits=1):
 for n in 'NC':measure(n)
r=pd.DataFrame(rows)
r.to_csv(o/'bukti/waktu.csv',index=False)
print(r.groupby('n')[['awal','perute','riwayat','pakar','total']].quantile([.5,.95]))

