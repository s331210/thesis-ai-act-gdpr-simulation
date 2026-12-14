import os
BASE=os.environ.get('THESIS_BASE', os.getcwd())  # cartella di lavoro con data/, work/ e results/
import numpy as np, pandas as pd, pickle, time, json, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feat import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
t0=time.time()
df = pd.read_pickle(os.path.join(BASE,'all.pkl')).reset_index(drop=True)
# split a livello di paziente, stratificato, 60/20/20 per sito
rng=0; split={}
for s in ['A','B']:
    p = df[df.site==s].groupby('pid').SepsisLabel.max()
    tr,rest = train_test_split(p.index.values, test_size=0.4, stratify=p.values, random_state=42)
    va,te = train_test_split(rest, test_size=0.5, stratify=p.loc[rest].values, random_state=43)
    split[s]={'train':set(tr),'val':set(va),'test':set(te)}
part = np.empty(len(df),dtype=object)
for s in ['A','B']:
    for k,v in split[s].items():
        part[(df.site==s).values & df.pid.isin(v).values]=k
df['part']=part
df.to_pickle(os.path.join(BASE,'all_part.pkl'))
X,names = features(perturb(df))
np.save(os.path.join(BASE,'X0.npy'),X); json.dump(names,open(os.path.join(BASE,'names.json'),'w'))
print('feat',X.shape,time.time()-t0)
for s in ['A','B']:
    for k in ['train','val','test']:
        m=(df.site==s)&(df.part==k)
        g=df[m].groupby('pid').SepsisLabel.max()
        print(s,k,'pazienti',len(g),'sepsi',int(g.sum()),'ore',int(m.sum()))
