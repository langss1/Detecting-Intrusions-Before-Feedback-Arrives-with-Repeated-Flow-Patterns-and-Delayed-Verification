from latih import *
import pyarrow.parquet as pq,pandas as pd
def make(n,st):
 b=np.load(o/'raw'/(n+'_base.npz'))
 x=b['x'];y=b['y'];s=b['split'];t=b['t']
 h=np.load(o/'raw'/(n+'_h.npy'),mmap_mode='r')
 rng=np.random.default_rng(41)
 cal=np.flatnonzero(s==1);mid=t[cal[len(cal)//2]]
 it=np.flatnonzero((s==0)|((s==1)&(t<mid)))
 iv=cal[t[cal]>=mid];ie=np.flatnonzero(s==(2 if st=='dev' else 3))
 sub=np.sort(rng.choice(it,min(400000,len(it)),replace=False))
 fast=o/'raw'/f'{n}_fast.npy'
 if not fast.exists():
  tab=o/'raw'/(n+'.parquet')
  def read(k):return pq.read_table(tab,columns=[k]).column(0)
  if n=='N':
   timecode=read('ltime').to_numpy()
  else:
   dic=read('Timestamp').combine_chunks().dictionary_encode()
   ts=pd.to_datetime(pd.Series(dic.dictionary.to_pylist()).map(lambda a:a+':00' if a.count(':')==1 else a),format='%d/%m/%Y %H:%M:%S')
   num=ts.astype('int64').to_numpy()//10**9+(ts.dt.hour.to_numpy()<8)*43200
   timecode=num[dic.indices.to_numpy()]+np.ceil(read('Flow Duration').to_numpy().astype('float32')/1e6).astype(int)
  ix=np.argsort(timecode,kind='stable')
  assert np.array_equal(timecode[ix]-timecode.min(),t)
  sp=read('source_port').to_numpy()[ix]
  fields=[np.digitize(sp,[1,1024,32768,49152])]
  if n=='N':
   for k in ['state','service']:
    fields.append(read(k).combine_chunks().dictionary_encode().indices.to_numpy(zero_copy_only=False)[ix])
  port=x[:,-1].astype('int64')+65536*x[:,-2].astype('int64')
  lenkey=np.minimum(x[:,1:3],65535).astype('int64')
  packet=np.minimum(x[:,3:5],255).astype('int64')
  bins=packet[:,0]*256+packet[:,1]
  raw=lenkey[:,0]*65536+lenkey[:,1]
  lag=1 if n=='N' else 60
  for key in (port,port*65536+bins,raw,port*(2**32)+raw):
   code=pd.factorize(key)[0].astype('int64')
   packed=code*(t.max()+1000)+t
   sortedkey=np.sort(packed)
   end=np.searchsorted(sortedkey,packed-lag)
   for window in (60,600):fields.append((end-np.searchsorted(sortedkey,packed-lag-window)).astype('float32'))
  fields+=[fields[-2]/(1+fields[-8]),fields[-1]/(1+fields[-7]),fields[-6]/(1+fields[-8])]
  np.save(fast,np.column_stack(fields).astype('float32'))
  print('features',n,time.perf_counter()-start,flush=True)
 z=np.load(fast,mmap_mode='r')
 def base(i):return np.column_stack([x[i],z[i]])
 def full(i):return np.column_stack([base(i),h[i]])
 kw=dict(max_iter=120,max_leaf_nodes=27,min_samples_leaf=35,l2_regularization=2.,early_stopping=False,random_state=41)
 model=o/'raw'/(n+'_model4.joblib')
 if st=='dev':
  a=H(**kw).fit(base(sub),y[sub]);c=H(**kw).fit(full(sub),y[sub])
  p=a.predict_proba(base(iv))[:,1];q=c.predict_proba(full(iv))[:,1]
  u=(max(.25,np.quantile(p[y[iv]==0],.992,method='higher'))+.25)/2
  diff=(((p>=.25)!=y[iv])*1-((q>=.25)!=y[iv])*1)*(1+2*y[iv])
  gain=G(max_iter=65,max_leaf_nodes=12,min_samples_leaf=150,l2_regularization=5,early_stopping=False,random_state=41).fit(np.column_stack([base(iv),p,abs(p-.25)]),diff)
  joblib.dump((a,c,gain,u),model)
  np.savez(o/'raw'/(n+'_cal4.npz'),i=iv,p=p,q=q,y=y[iv])
  print('cal',n,len(sub),len(iv),u,np.bincount(diff+3),flush=True)
 else:a,c,gain,u=joblib.load(model)
 p=a.predict_proba(base(ie))[:,1];q=c.predict_proba(full(ie))[:,1]
 g=gain.predict(np.column_stack([base(ie),p,abs(p-.25)]))
 np.savez_compressed(o/'bukti'/f'{n}_{st}_pred4.npz',p=p,q=q,gain=g,u=u)
 print(st,n,time.perf_counter()-start,time.process_time(),psutil.Process().memory_info().peak_wset,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=3,user_api='openmp'):
  for n in sys.argv[2:]:make(n,sys.argv[1])
