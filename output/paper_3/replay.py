from pathlib import Path
import numpy as np,pandas as pd,time,sys
o=Path(__file__).parent
sys.path.insert(0,str(o.parent))
from ukur import hasil
stage=sys.argv[1]
a=pd.read_csv(o/(stage+'.csv'))
n=len(a)//100
def get(k):return a[k].values[:100*n].reshape(n,100)
t=np.load(o/'kalibrasi.npy')
med=np.median(t)
slack=get('slack')
y=get('y')
p=get('p')>=.5
q=get('q')>=.5
gain=get('gain')
dur=get('ns')/med
rng=np.random.default_rng(41)
sim=rng.choice(t,(4000,10)).cumsum(1)/med
def chance(remaining,j=0):
 return np.searchsorted(np.sort(sim[:,j]),remaining,side='right')/len(sim)
rows=[]; costs={}; logs=[]
def run(name,rank,h=slack,service=dur):
 order=np.argsort(-rank,axis=1,kind='stable')[:,:10]
 if name=='slot':order=slot
 if name=='awal':order=order[:,:0]
 if name=='semua':order=np.tile(np.arange(100),(n,1))
 ids=np.arange(n)[:,None],order
 finish=service[ids].cumsum(1)
 ok=finish<=h[ids]
 mask=np.zeros_like(p)
 mask[ids]=ok
 pred=np.where(mask,q,p)
 fp=(pred&(y==0)).sum(1)
 fn=(~pred&(y==1)).sum(1)
 costs[name]=(fp+3*fn)*10
 rows.append(dict(policy=name,n=y.size,sent=order.size,late=order.size-ok.sum(),fp=fp.sum(),fn=fn.sum(),cost=costs[name].mean(),fixed=((p!=y)&(pred==y)).sum(),broken=((p==y)&(pred!=y)).sum(),p95=np.quantile(finish,.95) if order.size else 0))
 logs.append(pd.DataFrame(dict(policy=name,block=np.arange(n),fp=fp,fn=fn,late=(~ok).sum(1),cost=costs[name],order=[' '.join(map(str,row)) for row in order])))
run('awal',gain)
run('semua',gain,service=dur*0)
run('acak',rng.random(p.shape))
run('ambigu',-abs(get('p')-.5))
run('manfaat',gain)
run('langsung',get('direct'))
run('seketika',gain,service=dur*0)
run('tanpaTunggu',gain,h=slack*0+8)
run('peluang',gain*chance(slack))
from scipy.optimize import linear_sum_assignment
matrix=np.stack([gain*chance(slack,k) for k in range(10)],axis=1)
slot=np.array([linear_sum_assignment(m,maximize=True)[1] for m in matrix])
run('slot',gain)
policies=['slot','peluang','langsung','ambigu']
d=pd.DataFrame(rows)
print(d.round(4).to_string(index=False))
for k in policies: print(k,hasil(costs[k]-costs['manfaat']))
pd.concat(logs).to_csv(o/(stage+'_blok.csv'),index=False)
d.to_csv(o/(stage+'_metrik.csv'),index=False)


