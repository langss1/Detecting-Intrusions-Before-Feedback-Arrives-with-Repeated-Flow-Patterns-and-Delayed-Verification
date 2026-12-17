import numpy as np
def tahap(n,st,b,test,top,assignment,initial,p,q,u,a):
 for field,name in [('layanan','7'),('sumber','7s'),('pasangan','7p'),(None,'7beku')]:
  flag=np.zeros(p.shape,bool)
  if field:
   total,attacks=a[field+'_2_300'].T
   flag=((total>=3)&(total==attacks)).reshape(p.shape)
  local=np.where(flag,1.,u)
  initial[:]=local>=.5
  expert=(flag|(q>=.4))*1.
  amb=top(-abs(local-.5));pos=assignment(np.minimum(local,1-local))
  test('ambigu'+name,amb,True,expert)
  test('jarak'+name,pos,True,expert)
  if name=='7':
   i=np.arange(len(pos))[:,None]
   test('awal7',amb[:,:0],True,expert)
   test('edf7',np.sort(pos),True,expert)
   test('urut7',pos[i,np.argsort(abs(local[i,pos]-.5),kind='stable')],True,expert)
   test('jeda07',pos,False,expert)
   print('positif',n,flag.sum(),flush=True)
