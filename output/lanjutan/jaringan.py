from pathlib import Path
import numpy as np,pandas as pd,sys,time,joblib
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
o=Path(__file__).parent
out=o/'bukti'
def predict(n,st):
 f=out/f'{n}_{st}_pred.npz'
 if f.exists():return dict(np.load(f))
 a,c,g=joblib.load(o/'raw'/(n+'_model.joblib'))
 b=np.load(o/'raw'/(n+'_base.npz'))
 idx=np.flatnonzero(b['split']==(2 if st=='dev' else 3))
 x=b['x'][idx];h=np.load(o/'raw'/(n+'_h.npy'),mmap_mode='r')[idx]
 p=a.predict_proba(x)[:,1];q=c.predict_proba(np.column_stack([x,h]))[:,1]
 gain=g.predict(np.column_stack([x,p,abs(p-.25)]))
 pred=dict(p=p,q=q,gain=gain,t=b['t'][idx],y=b['y'][idx],family=b['family'][idx],idx=idx)
 np.savez_compressed(f,**pred)
 return pred
def run(n,st,rnd=1):
 start=time.perf_counter()
 b=predict(n,st);B=len(b['p'])//100
 def z(key):return b[key][:B*100].reshape(-1,100)
 p,q,y,t,gain=map(z,['p','q','y','t','gain'])
 rng=np.random.default_rng(41 if st=='dev' else 73)
 cal=np.load(out/'kalibrasi.npy');median=np.median(cal)
 service=np.load(out/'layanan.npy')
 dur=rng.choice(service,p.shape)/median
 h=np.broadcast_to(np.linspace(2,8,100),p.shape)
 w=(rng.choice(cal,(4000,10))/median).cumsum(1)
 prob=np.stack([np.searchsorted(np.sort(w[:,k]),h[0],side='right')/len(w) for k in range(10)])
 def assignment(g):
  return np.stack([linear_sum_assignment(row*prob,maximize=True)[1] for row in g])
 def top(g):return np.argsort(-g,axis=1,kind='stable')[:,:10]
 initial=p>=.25
 rows=[];logs=[]
 def test(name,order,clock=True,q2=q):
  ix=np.arange(B)[:,None],order
  finish=dur[ix].cumsum(axis=1)
  ok=finish*int(clock)<=h[ix]
  pred=initial.copy()
  pred[ix]=np.where(ok,q2[ix]>=.25,pred[ix])
  fp=(pred&(y==0)).sum(1);fn=(~pred&(y==1)).sum(1)
  fixed=((initial!=y)&(pred==y)).sum(1);broken=((initial==y)&(pred!=y)).sum(1)
  cost=(fp+3*fn)*10
  assert (fp+fn+fixed-broken==((initial!=y).sum(1))).all()
  logs.append(pd.DataFrame(dict(policy=name,block=np.arange(B),t=t[:,0],attacks=y.sum(1),fp=fp,fn=fn,cost=cost,ontime=ok.sum(1),fixed=fixed,broken=broken,order=[' '.join(map(str,v)) for v in order])))
  rows.append(dict(policy=name,n=y.size,attacks=y.sum(),sent=order.size,ontime=ok.sum(),fp=fp.sum(),fn=fn.sum(),fpr=100*fp.sum()/(y==0).sum(),recall=100*(1-fn.sum()/max(1,y.sum())),cost=cost.mean(),fixed=fixed.sum(),broken=broken.sum()))
 # identical requests for order controls
 amb=top(-abs(p-.25));val=top(gain);pos=assignment(gain)
 test('awal',val[:,:0]);test('ambigu',amb);test('manfaat',val)
 test('acak',top(rng.random(p.shape)));test('ambigu_edf',np.sort(amb))
 test('manfaat_edf',np.sort(val));test('posisi',pos)
 test('posisi_edf',np.sort(pos))
 a=np.arange(B)[:,None]
 test('posisi_nilai',pos[a,np.argsort(-gain[a,pos],axis=1,kind='stable')])
 test('tanpa_jeda',pos,False)
 test('semua',np.broadcast_to(np.arange(100),p.shape),False)
 if rnd>1:
  from revisi import tambahan
  tambahan(n,st,rnd,z,b,test,top,assignment,prob,amb,val,initial)
 r=pd.DataFrame(rows).set_index('policy')
 r['delta']=r.cost-r.loc['ambigu','cost']
 r.to_csv(out/f'{n}_{st}_r{rnd}.csv')
 pd.concat(logs).to_csv(out/f'{n}_{st}_r{rnd}_blok.csv.gz',index=False)
 print(n,st,rnd,'rows',len(b['p']),time.perf_counter()-start,time.process_time(),flush=True)
 print(r[['ontime','fp','fn','fpr','recall','cost','delta']].round(4).to_string(),flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=3,user_api='openmp'):
  for n in sys.argv[3:]:run(n,sys.argv[1],int(sys.argv[2]))
