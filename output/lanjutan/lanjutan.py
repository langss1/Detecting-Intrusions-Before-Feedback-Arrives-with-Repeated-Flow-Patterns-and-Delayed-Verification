import numpy as np
from scipy.special import logit
from pathlib import Path
o=Path(__file__).parent
def tambahan4(n,st,rnd,z,b,test,top,assignment,prob,initial,p,q,score,cutoff):
 a=np.load(o/'bukti'/f'{n}_{st}_pred4.npz')
 p,q,g=[a[k][:initial.size].reshape(initial.shape) for k in ('p','q','gain')]
 initial[:]=p>=.25
 z4=np.exp(-abs(logit(p.clip(1e-8,1-1e-8))-logit(.25)))
 pos=assignment(g);zz=assignment(z4);ii=np.arange(len(pos))[:,None]
 amb=top(-abs(p-.25))
 for name,order in [('awal4',amb[:,:0]),('ambigu4',amb),('nilai4',top(g)),('posisi4',pos),('posisi4_edf',np.sort(pos)),('posisi4_nilai',pos[ii,np.argsort(-g[ii,pos],kind='stable')]),('jarak4',zz),('jarak4_edf',np.sort(zz)),('jarak4_nilai',zz[ii,np.argsort(-z4[ii,zz],kind='stable')])]:test(name,order,True,q)
 test('tanpa_jeda4',pos,False,q);test('semua4',np.broadcast_to(np.arange(100),p.shape),False,q)
 u=float(a['u']);initial[:]=p>=u
 test('tengah4',pos,True,q);test('tengah_ambigu4',top(-abs(p-u)),True,q)
 if rnd>4:
  from akhir import lanjut
  lanjut(n,st,rnd,z,b,test,top,assignment,prob,initial,p,q,g)
