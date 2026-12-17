import numpy as np,pandas as pd,pyarrow.parquet as pq
from pathlib import Path
o=Path(__file__).parent
def keys(n,b,m):
 p=o/'raw'/(n+'.parquet')
 def read(k):return pq.read_table(p,columns=[k]).column(0)
 if n=='N':t=read('ltime').to_numpy()
 else:
  dic=read('Timestamp').combine_chunks().dictionary_encode()
  ts=pd.to_datetime(pd.Series(dic.dictionary.to_pylist()).map(lambda a:a+':00' if a.count(':')==1 else a),format='%d/%m/%Y %H:%M:%S')
  num=ts.astype('int64').to_numpy()//10**9+(ts.dt.hour.to_numpy()<8)*43200
  t=num[dic.indices.to_numpy()]+np.ceil(read('Flow Duration').to_numpy().astype('float32')/1e6).astype(int)
 ix=np.argsort(t,kind='stable')[b['idx'][:m]]
 assert (t[ix]-t.min()==b['t'][:m]).all()
 def enc(k):return read(k).combine_chunks().dictionary_encode().indices.to_numpy()[ix].astype('int64')
 src=enc('source_ip');dst=enc('destination_ip')
 x=np.load(o/'raw'/(n+'_base.npz'))['x'][b['idx'][:m]]
 service=x[:,-1].astype('int64')+65536*x[:,-2].astype('int64')
 packet=np.minimum(x[:,3:5],255).astype('int64')
 shape=packet[:,0]*256+packet[:,1]
 return {'sumber':src,'pasangan':src*(dst.max()+1)+dst,'layanan':src*(service.max()+1)+service,'pola':service*65536+shape}
def memory(n,st,b,m):
 rng=np.random.default_rng(41 if st=='dev' else 73)
 t=b['t'][:m];y=b['y'][:m]
 group=keys(n,b,m)
 choices=np.argsort(rng.random((m//100,100)),axis=1)[:,:2]+(100*np.arange(m//100))[:,None]
 z={'contoh':choices}
 for rate,delay in [(2,300),(1,300),(2,900)]:
  chosen=choices[:,:rate].ravel()
  # Feedback revealed only after the entire collection block and guard interval.
  reveal=t[(chosen//100)*100+99]+delay+(1 if n=='N' else 60)
  for field,v in group.items():
   unit=int(t.max())+10000
   a=pd.factorize(v)[0].astype('int64')
   all_times=a*unit+t
   eligible=a[chosen]*unit+reveal
   order=np.argsort(eligible)
   times=eligible[order];idx=chosen[order]
   right=np.searchsorted(times,all_times,side='left')
   left=np.searchsorted(times,all_times-3600)
   assert (right>=left).all()
   active=right>left
   assert (reveal[order[right[active]-1]]<t[active]).all()
   sums=np.r_[0,y[idx].cumsum()]
   z[f'{field}_{rate}_{delay}']=np.column_stack([right-left,sums[right]-sums[left]]).astype('int32')
 return z
def respons(n,st,rnd,b,test,top,assignment,initial,p,q,u):
 f=o/'bukti'/f'{n}_{st}_memori.npz'
 if not f.exists():np.savez_compressed(f,**memory(n,st,b,p.size))
 a=np.load(f)
 def rule(key,rate,delay):
  count,attack=a[f'{key}_{rate}_{delay}'].T
  conf=attack/np.maximum(count,1)
  return np.where((count>=3)&(conf>=.95),1,np.where((count>=3)&(conf<=.05),0,-1)).reshape(p.shape)
 for keys,rate,delay,name in [(('layanan','pola'),2,300,'6'),(('layanan',),2,300,'layanan'),(('pola',),2,300,'pola'),(('sumber',),2,300,'sumber'),(('pasangan',),2,300,'pasangan'),(('layanan','pola'),1,300,'satu'),(('layanan','pola'),2,900,'lambat')]:
  v=rule(keys[0],rate,delay)
  if len(keys)>1:
   w=rule(keys[1],rate,delay)
   v=np.where(v==-1,w,np.where((w!=-1)&(w!=v),-1,v))
  p6=np.where(v==-1,u,v);q6=np.where(v==-1,q,v)
  initial[:]=p6>=.5
  amb=top(-abs(p6-.5));pos=assignment(np.minimum(p6,1-p6))
  test('ambigu'+name,amb,True,q6);test('jarak'+name,pos,True,q6)
  if name=='6':
   i=np.arange(len(p))[:,None]
   test('awal6',amb[:,:0],True,q6)
   test('edf6',np.sort(pos),True,q6)
   test('urut6',pos[i,np.argsort(abs(p6[i,pos]-.5),kind='stable')],True,q6)
   test('penuh6',np.broadcast_to(np.arange(100),p.shape),False,q6)
   print('dukungan',n,(v!=-1).sum(),(v==1).sum(),flush=True)
 if rnd>6:
  from selektif import tahap
  tahap(n,st,b,test,top,assignment,initial,p,q,u,a)
