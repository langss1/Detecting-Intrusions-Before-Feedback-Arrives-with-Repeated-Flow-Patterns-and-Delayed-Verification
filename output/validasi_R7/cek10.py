from pathlib import Path
import numpy as np
import csv
p=Path(__file__).resolve().parent/'hasil'
def csvrows(file):
 with (p/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def proof(n,s):
 return dict(np.load(p/'bukti'/(n+s+'.npz'),allow_pickle=False))
groups={'awal':'E2 F2 G2 H2 I2','tambahan':'J7 K7 L7 M7 N7','transfer':'P9 Q9','batas':'R9 S9','uji':'T9 U9','baru':'V9 W9','ssdp':'X9'}
groups['semua']=groups['awal']+' '+groups['tambahan']
def validate(r,counts):
 n,pos,fp,fn=counts
 assert tuple(int(r[j]) for j in ['n','attacks','fp','fn'])==tuple(counts)
 assert abs(float(r['recall'])-100*(pos-fn)/pos)<1e-8
 assert abs(float(r['fpr'])-100*fp/(n-pos))<1e-8
 assert abs(float(r['cost'])-1000*(3*fn+fp)/n)<1e-8
daily=csvrows('day10.csv');summary=csvrows('summary10.csv')
m={}
for r in daily:
 if r['rule']!='p10':continue
 n=r['data']
 a=proof(n,'');b=proof(n,'_6');e=proof(n,'_8');j=proof(n,'_9')
 y=a['y']
 alerts=[proof(n,'_10')['trigger'],b['s'],np.logical_and(b['f'],e['safe']),b['d'],e['u'],j['h']]
 if n in ['C','N','Cd','Nd']:alerts.append(a['base'])
 h=np.any(alerts,axis=0)
 tn,fp,fn,tp=np.bincount(y.astype('uint8')*2+h,minlength=4).astype('int64')
 m[n]=np.array([len(y),fn+tp,fp,fn],dtype='int64')
 validate(r,m[n])
assert len(m)==23
for r in summary:
 if r['rule']=='p10':validate(r,sum(m[n] for n in groups[r['data']].split()))
for r in daily+summary:validate(r,[int(r[j]) for j in ['n','attacks','fp','fn']])
print('OK',len(m),len(daily),len(summary),sum(int(c[0]) for c in m.values()))
