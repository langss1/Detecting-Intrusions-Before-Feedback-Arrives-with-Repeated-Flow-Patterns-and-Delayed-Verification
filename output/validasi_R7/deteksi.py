from pathlib import Path
import numpy as np,pandas as pd,time,sys
p=Path(__file__).resolve().parent
o=p/'hasil'
old=p.parent/'validasi_R6'
dev=['E2','F2','G2','H2','I2','N','C','Cd','Nd']
fresh=['J7','K7','L7','M7','N7']
def bins(x):
 return np.floor(np.log2(1+np.maximum(x,0))).clip(0,63).astype('int64')
def keys(x,n):
 port=x[:,-1].astype('int64')
 pkt=port
 for j in [3,4]:pkt=pkt*64+bins(x[:,j])
 size=pkt
 for j in [1,2]:size=size*64+bins(x[:,j])
 win=size if n in ['N','Nd'] else size*64+bins(x[:,18])
 return {'port':port,'pkt':pkt,'size':size,'win':win}
def counts(k,tcp):
 # Rank runs in a sorted block and invert the sorting permutation.
 z=np.where(tcp,k,-1).reshape(-1,100)
 ix=np.argsort(z,axis=1,kind='stable')
 v=np.take_along_axis(z,ix,axis=1).ravel()
 mask=np.r_[True,v[1:]!=v[:-1]];mask[::100]=True
 length=np.diff(np.r_[np.flatnonzero(mask),len(v)])
 out=np.empty(z.shape,'int16')
 np.put_along_axis(out,ix,np.repeat(length.astype('int16'),length).reshape(z.shape),axis=1)
 return out.ravel()*tcp
def get(n):
 return dict(np.load((p if n in fresh else old)/'input'/(n+'.npz')))
def pred(n,seed=73):
 if n.endswith('d'):seed=41
 b=(p if n in fresh else old)/'hasil'
 return dict(np.load(b/f'{n}_300_{seed}.npz'))
def scores(a,n):
 x=a['x'];t=a['t']
 tcp=x[:,-2]==(2 if n in ['N','Nd'] else 0)
 return {**{k:counts(g,tcp).astype('uint8') for k,g in keys(x,n).items()},'span':(t[99::100]-t[::100]).repeat(100).astype('int32')}
def evalrow(n,key,y,v):
 fn=(y&~v).sum();fp=(~y&v).sum()
 return [n,key,len(y),y.sum(),fp,fn,100*fp/(~y).sum(),100*(1-fn/y.sum()),1000.0*(float(fp)+3.0*fn)/len(y)]
def previous(n):
 z=pred(n);b=(p if n in fresh else old)/'hasil'
 s=np.load(b/(n+'_signal.npz'))['s']
 return z['y'],z['base']|(z['prob'][0]>=30/32)|s
def save(rows,k):
 df=pd.DataFrame(rows,columns='data rule n attacks fp fn fpr recall cost'.split())
 df.to_csv(o/f'round{k}.csv',index=False)
 sub=df[df.data.isin(dev[:5])]
 s=sub.groupby('rule')[['n','attacks','fp','fn']].sum()
 s['recall']=100*(1-s.fn/s.attacks)
 s['fpr']=100*s.fp/(s.n-s.attacks)
 s['maxFPR']=sub.groupby('rule').fpr.max()
 for day in ['N','C','Cd','Nd']:s['FP_'+day]=df[df.data==day].set_index('rule').fpr
 s.sort_values('recall',ascending=False).to_csv(o/f'result{k}.csv')
 print(s.sort_values('recall',ascending=False).iloc[:,:].round(3).to_string(),flush=True)
if __name__=='__main__':
 start=time.perf_counter();rows=[]
 for n in dev:
  a=get(n);q=scores(a,n);np.savez_compressed(o/(n+'_feat.npz'),**q)
  y,base=previous(n)
  assert np.array_equal(y,a['y'])
  rows.append(evalrow(n,'R6',y,base))
  for mode in ['port','pkt','size','win']:
   for span in [1,5,10000000]:
    for cut in [10,20,40]:
     v=(q[mode]>=cut)&(q['span']<=span)
     rows.append(evalrow(n,f'{mode}_{span}_{cut}',y,base|v))
  print(n,round(time.perf_counter()-start,1),flush=True)
 save(rows,4)

