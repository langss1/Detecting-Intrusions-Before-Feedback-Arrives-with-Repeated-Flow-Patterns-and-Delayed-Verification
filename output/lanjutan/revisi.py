from pathlib import Path
import numpy as np
o=Path(__file__).parent
def tambahan(n,st,rnd,z,b,test,top,assignment,prob,amb,val,initial):
 a=np.load(o/'bukti'/f'{n}_{st}_pred2.npz')
 def grid(k):return a[k][:initial.size].reshape(initial.shape)
 p,q,g,m=map(grid,['p','q','gain','mix'])
 u,v,w=[float(a[k]) for k in 'uvw']
 initial[:]=p>=.25
 test('baru025',top(-abs(p-.25)),True,q)
 initial[:]=p>=u
 a2=top(-abs(p-u));v2=top(g);pos=assignment(g)
 final=np.where(q>=v,1.,0.);blend=(m>=w)*1.
 test('awal2',v2[:,:0],True,final)
 test('ambigu2',a2,True,final);test('manfaat2',v2,True,final)
 test('posisi2',pos,True,final);test('posisi2_edf',np.sort(pos),True,final)
 i=np.arange(len(pos))[:,None]
 test('posisi2_nilai',pos[i,np.argsort(-g[i,pos],axis=1,kind='stable')],True,final)
 test('gabung2',pos,True,blend);test('ambigu_gabung2',a2,True,blend)
 test('tanpa_jeda2',pos,False,final)
 test('semua2',np.broadcast_to(np.arange(100),p.shape),False,final)
 if rnd>=3:
  from adaptasi import adapt
  adapt(n,st,rnd,z,b,test,top,assignment,prob,initial,p,q,g,u,v)
