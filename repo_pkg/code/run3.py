import os
BASE=os.environ.get('THESIS_BASE', os.getcwd())  # cartella di lavoro con data/, work/ e results/
os.makedirs(os.path.join(BASE,'work/out'),exist_ok=True)
import numpy as np, pandas as pd, json, pickle, sys, time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feat import *
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
df=pd.read_pickle(os.path.join(BASE,'all_part.pkl')); X0=np.load(os.path.join(BASE,'X0.npy')); names=json.load(open(os.path.join(BASE,'names.json')))
CM=np.array(['EtCO2' not in n for n in names]); X0=X0[:,CM]
models=pickle.load(open(os.path.join(BASE,'work/out/models.pkl'),'rb'))
y=df.SepsisLabel.values; site=df.site.values; part=df.part.values
idx=lambda s,k: np.where((site==s)&(part==k))[0]
logit=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def pagg(ix,score):
    d=pd.DataFrame({'pid':df.pid.values[ix],'y':y[ix],'s':score})
    cs=d.groupby('pid',sort=False).y.cumsum(); inc=(cs-d.y)==0
    ps=d[inc].groupby('pid',sort=False).s.max(); py=d.groupby('pid',sort=False).y.max().loc[ps.index]
    return ps.values,py.values
def thr_rate(ix,score,rate=0.18):
    ps,_=pagg(ix,score); return np.quantile(ps,1-rate)
def alerts(ix,score,thr):
    ps,py=pagg(ix,score); a=ps>=thr
    tp=(a&(py==1)).sum(); fp=(a&(py==0)).sum(); fn=((~a)&(py==1)).sum()
    return dict(sens=float(tp/(tp+fn)),ppv=float(tp/max(tp+fp,1)),alert_rate=float(a.mean()),lead=None)
S={}
P={}
for s in 'AB':
    for k in ['val','test']: P[(s,s,k)]=models[s].predict_proba(X0[idx(s,k)])[:,1]
for s,t in [('A','B'),('B','A')]:
    for k in ['val','test']: P[(s,t,k)]=models[s].predict_proba(X0[idx(t,k)])[:,1]
for s,t in [('A','A'),('B','B'),('A','B'),('B','A')]:
    thr=thr_rate(idx(s,'val'),P[(s,s,'val')])      # soglia fissata sul sito di origine
    r=alerts(idx(t,'test'),P[(s,t,'test')],thr)
    thr_loc=thr_rate(idx(t,'val'),P[(s,t,'val')])  # soglia rifissata sul sito di destinazione
    r['local']=alerts(idx(t,'test'),P[(s,t,'test')],thr_loc)
    r['oe_val']=float(y[idx(t,'val')].mean()/P[(s,t,'val')].mean()); r['oe_test']=float(y[idx(t,'test')].mean()/P[(s,t,'test')].mean())
    S['%s_to_%s'%(s,t)]=r
# H3: differenze appaiate con bootstrap per cluster
H={}
for s in 'AB':
    ix=idx(s,'test'); sub=df.iloc[ix]; yy=y[ix]; base=P[(s,s,'test')]
    pid=pd.factorize(df.pid.values[ix])[0]; n=pid.max()+1
    sc={'base':base}
    m2,keep=models[s+'_nosince']; sc['nosince']=m2.predict_proba(X0[ix][:,keep])[:,1]
    sc['mask75']=models[s].predict_proba(features(perturb(sub,mask_p=0.75,seed=1))[0][:,CM])[:,1]
    sc['mask50']=models[s].predict_proba(features(perturb(sub,mask_p=0.5,seed=1))[0][:,CM])[:,1]
    sc['delay6']=models[s].predict_proba(features(perturb(sub,delay=6))[0][:,CM])[:,1]
    nl=nlab24(sub); lowm=(nl==0); highm=(nl>=10)
    rng=np.random.default_rng(3); rows=[]
    for b in range(1000):
        w=np.bincount(rng.integers(0,n,n),minlength=n)[pid]
        r={k:roc_auc_score(yy,v,sample_weight=w) for k,v in sc.items()}
        r.update({k+'_pr':average_precision_score(yy,v,sample_weight=w) for k,v in sc.items()})
        r['str0']=roc_auc_score(yy[lowm],base[lowm],sample_weight=w[lowm]); r['str10']=roc_auc_score(yy[highm],base[highm],sample_weight=w[highm])
        rows.append(r)
    D=pd.DataFrame(rows); out={}
    for k in ['nosince','mask50','mask75','delay6']:
        for suff in ['','_pr']:
            d=D[k+suff]-D['base'+suff]; out[k+suff]=dict(delta=float((roc_auc_score(yy,sc[k]) if suff=='' else average_precision_score(yy,sc[k]))-(roc_auc_score(yy,base) if suff=='' else average_precision_score(yy,base))),ci=[float(d.quantile(.025)),float(d.quantile(.975))])
    d=D['str10']-D['str0']; out['str_diff']=dict(delta=float(roc_auc_score(yy[highm],base[highm])-roc_auc_score(yy[lowm],base[lowm])),ci=[float(d.quantile(.025)),float(d.quantile(.975))])
    out['str0_ci']=[float(D.str0.quantile(.025)),float(D.str0.quantile(.975))]; out['str10_ci']=[float(D.str10.quantile(.025)),float(D.str10.quantile(.975))]
    H[s]=out; print('H3',s,flush=True)
M={c:[float(df[df.site==s][c].isna().mean()) for s in 'AB'] for c in ['HCO3','Chloride','BaseExcess','DBP','PTT','Lactate','Temp']}
json.dump(dict(S=S,H=H,M=M),open(os.path.join(BASE,'work/out/results3.json'),'w'),indent=1)
print(json.dumps(S,indent=0)); print(json.dumps(H,indent=0)); print(M)
