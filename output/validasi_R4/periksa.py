from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'hasil'
for n in 'NC':
 d=pd.read_csv(o/f'{n}_cells.csv')
 assert len(d)==124
 z=np.load(o/f'{n}_blocks.npz')
 assert np.allclose(d.J,z['J'].mean(2).ravel()) and np.allclose(d.J,10*(d.fp+3*d.fn)/len(z['t']))
 a=d[d.seed!=73].groupby('cell').J.mean()
 e=pd.read_csv(o/f'{n}_effect.csv').set_index('contrast')
 assert np.isclose(e.loc['interaction','delta'],(a.AA-a.AG)-(a.GA-a.GG))
 assert np.isclose(e.loc['AA-GG','delta'],a.AA-a.GG)
 t=pd.read_csv(o/f'{n}_elapsed.csv')
 assert np.allclose(t.J,(t.fp+3*t.fn)/50)
 assert (t[t.ms>=1000].groupby('ms').J.nunique()==1).all()
 print(n,'124 kontras sel dan enam baris waktu sesuai.')
