from pathlib import Path
import sys,time,gc,os
import numpy as np,pandas as pd,pyarrow.parquet as pq
o=Path(__file__).parent
start=time.perf_counter()
def prepare(n):
 p=o/'raw'/(n+'.parquet')
 cn=['source_ip','destination_ip','destination_port','protocol','attack_label']
 if n=='N':
  f='dur sbytes dbytes spkts dpkts sttl dttl sloss dloss sload dload swin dwin smeansz dmeansz sjit djit sintpkt dintpkt tcprtt synack ackdat'.split()
  meta=['ltime','binary_label']
 else:
  f=['Flow Duration','Total Length of Fwd Packets','Total Length of Bwd Packets','Total Fwd Packets','Total Backward Packets','Fwd Packet Length Max','Fwd Packet Length Min','Bwd Packet Length Max','Bwd Packet Length Min','Flow IAT Mean','Flow IAT Std','SYN Flag Count','RST Flag Count','PSH Flag Count','ACK Flag Count','FIN Flag Count','Fwd Header Length','Bwd Header Length','Init_Win_bytes_forward','Init_Win_bytes_backward','Active Mean','Idle Mean']
  meta=['Timestamp']
 # convert columns individually, never export host identities
 cols={}
 for k in cn+meta+f:
  a=pq.read_table(p,columns=[k],use_threads=False).column(0)
  if k in ['source_ip','destination_ip','attack_label','protocol','Timestamp']:
   dic=a.combine_chunks().dictionary_encode()
   codes=dic.indices.to_numpy(zero_copy_only=False)
   if k=='Timestamp':
    ts=pd.to_datetime(pd.Series(dic.dictionary.to_pylist()).map(lambda a:a+':00' if a.count(':')==1 else a),format='%d/%m/%Y %H:%M:%S',errors='raise')
    num=ts.astype('int64').to_numpy()//10**9
    num+=(ts.dt.hour.to_numpy()<8)*43200
    cols[k]=num[codes]
   elif k=='attack_label':
    labels=np.array([str(v).strip().lower() for v in dic.dictionary.to_pylist()])
    cols['family']=codes.astype(np.int16)
    cols['y']=(~np.isin(labels,['normal','benign']))[codes].astype('int8')
   else:cols[k]=codes.astype(np.int32)
  else:cols[k]=a.to_numpy(zero_copy_only=False).astype(np.int64 if k in ['ltime','destination_port','binary_label'] else np.float32)
 if n=='N':
  assert np.array_equal(cols['binary_label'],cols['y'])
  t=cols['ltime']
 else:t=cols['Timestamp']+np.ceil(cols[f[0]]/1e6).astype(int)
 idx=np.argsort(t,kind='stable')
 t=t[idx]
 y=cols['y'][idx]
 ts=t-t[0]
 if n=='N':
  feb=t[t>=1422748800]
  cut=feb[(len(feb)*np.array([.2,.35,.6])).astype(int)]
  split=np.searchsorted(cut,t,side='right')
 else:
  day=((t-1499040000)//86400)
  print('days',np.unique(day,return_counts=True),flush=True)
  split=np.searchsorted([2,3,4],day,side='right')
 print(n,len(t),np.bincount(split),np.bincount(split,weights=y),flush=True)
 src=cols['source_ip'][idx].astype('int64')
 dst=cols['destination_ip'][idx].astype('int64')
 port=cols['destination_port'][idx].astype('int64')
 base=np.column_stack([cols[k][idx] for k in f]+[cols['protocol'][idx],port]).astype(np.float32)
 assert np.isfinite(base).all() and port.min()>=0 and port.max()<=65535
 np.savez(o/'raw'/(n+'_base.npz'),t=ts,y=y,split=split.astype('int8'),x=base,family=cols['family'][idx])
 del cols,base
 gc.collect()
 def counts(key):
  lab=pd.factorize(key)[0].astype('int64')
  packed=lab*(int(ts.max())+200)+ts
  z=np.sort(packed)
  # exclude simultaneous records and one second of timestamp uncertainty
  lag=1 if n=='N' else 60
  return (np.searchsorted(z,packed-lag)-np.searchsorted(z,packed-lag-60)).astype(np.int32)
 hx=[]
 for g in (src,dst,src*(dst.max()+1)+dst,src*65536+port,dst*65536+port,port):
  hx.append(counts(g))
 h=np.column_stack(hx).astype('float32')
 np.save(o/'raw'/(n+'_h.npy'),np.column_stack([h,h[:,2]/(1+h[:,0]),h[:,3]/(1+h[:,0]),h[:,4]/(1+h[:,1])]).astype('float32'))
 print(n,'done',time.perf_counter()-start,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:prepare(n)

