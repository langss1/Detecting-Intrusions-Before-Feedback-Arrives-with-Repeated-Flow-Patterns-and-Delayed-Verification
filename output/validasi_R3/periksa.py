from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'hasil'
stats=pd.read_csv(o/'IDS_stats.csv')
for n in 'NC':
 z=np.load(o/f'{n}_block.npz')
 df=pd.read_csv(o/f'{n}_sim.csv')
 for (mode,k),v in df.groupby(['mode','method']):
  assert len(v)==30
  assert np.allclose(v.cost,z[mode+k].mean(1))
  assert np.allclose(v.cost,10*(v.fp+3*v.fn)/len(z['t']))
 for r in stats[stats.data==n].itertuples():
  diff=z[r.mode+'A'].astype(float)-z[r.mode+r.ref]
  assert np.isclose(r.delta,diff.mean())
  if r.ref=='G' and r.mode=='flat':assert (diff==0).all()
  if r.ref=='G' and r.mode in ['base','shuffle']:assert (diff.mean(1)<0).all()
 print(n,len(df),'baris kebijakan cocok dengan biaya blok.')
 c=pd.read_csv(o/'cpu.csv')
 for r in c[c.data==n].itertuples():
  assert np.isclose((r.fp+3*r.fn)/50,r.cost)
  if r.deadline=='old':assert r.on==0
print('Pemeriksaan selesai.')
