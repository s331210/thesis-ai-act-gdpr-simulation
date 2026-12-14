import os
BASE=os.environ.get('THESIS_BASE', os.getcwd())  # cartella di lavoro con data/, work/ e results/
os.makedirs(os.path.join(BASE,'work/out'),exist_ok=True)
# Analisi di robustezza per l'osservazione 2: confronto fra siti sul solo insieme di variabili con disponibilita' comparabile
import numpy as np, pandas as pd, json, sys, time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feat import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
t0=time.time()
df=pd.read_pickle(os.path.join(BASE,'all_part.pkl')); X0=np.load(os.path.join(BASE,'X0.npy')); names=json.load(open(os.path.join(BASE,'names.json')))
CM=np.array(['EtCO2' not in n for n in names]); X0=X0[:,CM]; names=[n for n,k in zip(names,CM) if k]
y=df.SepsisLabel.values; site=df.site.values; part=df.part.values
idx=lambda s,k: np.where((site==s)&(part==k))[0]
mk=lambda: HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,max_leaf_nodes=31,min_samples_leaf=200,l2_regularization=1.0,random_state=0)
vars_=[c for c in CLIN if c!='EtCO2']
mA=df[df.site=='A'][vars_].isna().mean(); mB=df[df.site=='B'][vars_].isna().mean()
diff=(mA-mB).abs()
THR=0.05
common=[c for c in vars_ if diff[c]<=THR]; dropped=[c for c in vars_ if diff[c]>THR]
keep=[i for i,n in enumerate(names) if (n in common) or (n.replace('since_','') in common) or n in STATIC]
print('comuni',len(common),'esclusi',dropped,flush=True)
models={s:mk().fit(X0[idx(s,'train')][:,keep],y[idx(s,'train')]) for s in 'AB'}
def boot_auc(ix,p,B=1000,seed=7):
    pid=pd.factorize(df.pid.values[ix])[0]; n=pid.max()+1; rng=np.random.default_rng(seed); yy=y[ix]; o=[]
    for b in range(B):
        w=np.bincount(rng.integers(0,n,n),minlength=n)[pid]; o.append(roc_auc_score(yy,p,sample_weight=w))
    return [float(np.quantile(o,.025)),float(np.quantile(o,.975))]
R={'common':common,'dropped':dropped,'miss_diff':{c:float(diff[c]) for c in vars_},'thr_miss_diff':THR}
for s,t in [('A','A'),('B','B'),('A','B'),('B','A')]:
    ix=idx(t,'test'); p=models[s].predict_proba(X0[ix][:,keep])[:,1]
    R['%s_to_%s'%(s,t)]=dict(auroc=float(roc_auc_score(y[ix],p)),auprc=float(average_precision_score(y[ix],p)),ci=boot_auc(ix,p))
    print(s,t,R['%s_to_%s'%(s,t)],flush=True)
json.dump(R,open(os.path.join(BASE,'work/out/results4.json'),'w'),indent=1)
print('done',time.time()-t0)
