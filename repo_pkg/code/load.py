import os
BASE=os.environ.get('THESIS_BASE', os.getcwd())  # cartella di lavoro con data/, work/ e results/
import pandas as pd, numpy as np, glob, os, sys
def load(root, site):
    fs = sorted(glob.glob(os.path.join(root, '*.psv')))
    out=[]
    for f in fs:
        d = pd.read_csv(f, sep='|')
        d['pid'] = os.path.basename(f)[:-4]
        d['site'] = site
        out.append(d)
    return pd.concat(out, ignore_index=True)
if __name__=='__main__':
    A = load(os.path.join(BASE,'data/training_setA'),'A')
    B = load(os.path.join(BASE,'data/training_setB'),'B')
    df = pd.concat([A,B], ignore_index=True)
    df.to_parquet(os.path.join(BASE,'all.parquet')) if False else df.to_pickle(os.path.join(BASE,'all.pkl'))
    for s,g in df.groupby('site'):
        p = g.groupby('pid').SepsisLabel.max()
        print(s, 'pazienti', len(p), 'sepsi', int(p.sum()), 'prev pz %.4f'%p.mean(), 'ore', len(g), 'prev ore %.4f'%g.SepsisLabel.mean())
    print(df.columns.tolist())
    print(df.isna().mean().round(3).to_string())
