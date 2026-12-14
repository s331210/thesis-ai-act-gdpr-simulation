import os
BASE=os.environ.get('THESIS_BASE', os.getcwd())  # cartella di lavoro con data/, work/ e results/
os.makedirs(os.path.join(BASE,'work/out'),exist_ok=True)
import numpy as np, pandas as pd, json, time, sys, pickle
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feat import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
t0=time.time()
def log(*a): print('[%5.0fs]'%(time.time()-t0),*a,flush=True)
df = pd.read_pickle(os.path.join(BASE,'all_part.pkl'))
X0 = np.load(os.path.join(BASE,'X0.npy')); names=json.load(open(os.path.join(BASE,'names.json')))
CM=np.array(['EtCO2' not in n for n in names]); X0=X0[:,CM]; names=[n for n,k in zip(names,CM) if k]
y = df.SepsisLabel.values
site=df.site.values; part=df.part.values
idx = lambda s,k: np.where((site==s)&(part==k))[0]
def mk(): return HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,max_leaf_nodes=31,min_samples_leaf=200,l2_regularization=1.0,random_state=0)
models={}
for s in 'AB':
    tr=idx(s,'train'); m=mk().fit(X0[tr],y[tr]); models[s]=m; log('trained',s,len(tr))
    if s=='A' or True:
        keep=[i for i,n in enumerate(names) if not n.startswith('since_')]
        m2=mk().fit(X0[tr][:,keep],y[tr]); models[s+'_nosince']=(m2,keep); log('trained nosince',s)
pickle.dump(models,open(os.path.join(BASE,'work/out/models.pkl'),'wb'))
logit=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def patient_agg(ix,score):
    d=pd.DataFrame({'pid':df.pid.values[ix],'y':y[ix],'s':score})
    cs=d.groupby('pid',sort=False).y.cumsum()
    inc=(cs-d.y)==0
    g=d[inc].groupby('pid',sort=False)
    ps=g.s.max(); py=d.groupby('pid',sort=False).y.max().loc[ps.index]
    return ps.values,py.values,ps.index.values
def calib(yy,p,w=None):
    lg=logit(p).reshape(-1,1)
    lr=LogisticRegression(penalty=None,max_iter=200).fit(lg,yy,sample_weight=w)
    return float(lr.intercept_[0]),float(lr.coef_[0][0])
def ece(yy,p,bins=10):
    q=np.quantile(p,np.linspace(0,1,bins+1)); q[-1]+=1e-9; b=np.clip(np.digitize(p,q[1:-1]),0,bins-1)
    return float(sum(abs(yy[b==k].mean()-p[b==k].mean())*(b==k).mean() for k in range(bins) if (b==k).any()))
def thr_for_sens(ix,score,target=0.80):
    ps,py,_=patient_agg(ix,score)
    pos=np.sort(ps[py==1])
    k=int(np.floor((1-target)*len(pos)))
    return pos[k]   # soglia: almeno target dei positivi ha punteggio >= soglia
def alert_metrics(ix,score,thr):
    ps,py,_=patient_agg(ix,score)
    a=ps>=thr
    tp=(a&(py==1)).sum(); fp=(a&(py==0)).sum(); fn=((~a)&(py==1)).sum()
    return dict(sens=float(tp/(tp+fn)),ppv=float(tp/max(tp+fp,1)),alert_rate=float(a.mean()),n=int(len(py)),npos=int(py.sum()))
def boot(ix,score,fn,B=1000,seed=0):
    """bootstrap per cluster (paziente) tramite pesi; fn(y,score,w,...) restituisce dict di metriche orarie"""
    pid=pd.factorize(df.pid.values[ix])[0]; n=pid.max()+1
    rng=np.random.default_rng(seed); out=[]
    for b in range(B):
        w=np.bincount(rng.integers(0,n,n),minlength=n)[pid]
        out.append(fn(y[ix],score,w))
    out=pd.DataFrame(out)
    return {c:[float(out[c].quantile(.025)),float(out[c].quantile(.975))] for c in out.columns}
def hour_metrics(yy,p,w=None):
    return dict(auroc=roc_auc_score(yy,p,sample_weight=w),auprc=average_precision_score(yy,p,sample_weight=w))
def hour_metrics_cal(yy,p,w=None):
    r=hour_metrics(yy,p,w); r['slope']=calib(yy,p,w)[1]; return r
def pat_boot(ix,score,B=1000,seed=1):
    ps,py,pids=patient_agg(ix,score)
    rng=np.random.default_rng(seed); out=[]
    for b in range(B):
        w=np.bincount(rng.integers(0,len(py),len(py)),minlength=len(py))
        out.append(dict(pauroc=roc_auc_score(py,ps,sample_weight=w),pauprc=average_precision_score(py,ps,sample_weight=w)))
    out=pd.DataFrame(out)
    return {c:[float(out[c].quantile(.025)),float(out[c].quantile(.975))] for c in out.columns}
R={}
def full(label,ix,p,thr):
    yy=y[ix]
    r=dict(label=label,n_hours=int(len(ix)),prev_hour=float(yy.mean()))
    r.update(hour_metrics(yy,p)); a,b=calib(yy,p); r.update(cal_int=a,cal_slope=b,oe=float(yy.mean()/p.mean()),brier=float(brier_score_loss(yy,p)),ece=ece(yy,p))
    ps,py,_=patient_agg(ix,p); r.update(pauroc=float(roc_auc_score(py,ps)),pauprc=float(average_precision_score(py,ps)),pprev=float(py.mean()),pn=int(len(py)),pnpos=int(py.sum()))
    r.update(alert_metrics(ix,p,thr))
    r['ci_hour']=boot(ix,p,hour_metrics_cal,B=1000)
    r['ci_pat']=pat_boot(ix,p)
    return r
# punteggi di base
P={}
for s in 'AB':
    for k in ['val','test']:
        ix=idx(s,k); P[(s,k,'own')]=models[s].predict_proba(X0[ix])[:,1]
for s,t in [('A','B'),('B','A')]:
    for k in ['val','test']:
        ix=idx(t,k); P[(s,k+'_on_'+t,'x')]=models[s].predict_proba(X0[ix])[:,1]
log('scores')
thrA=thr_for_sens(idx('A','val'),P[('A','val','own')]); thrB=thr_for_sens(idx('B','val'),P[('B','val','own')])
# H4/H5: matrice di trasferimento
R['in_A']=full('A->A',idx('A','test'),P[('A','test','own')],thrA); log('inA')
R['in_B']=full('B->B',idx('B','test'),P[('B','test','own')],thrB); log('inB')
R['A_to_B']=full('A->B',idx('B','test'),P[('A','test_on_B','x')],thrA); log('AtoB')
R['B_to_A']=full('B->A',idx('A','test'),P[('B','test_on_A','x')],thrB); log('BtoA')
# ricalibrazione logistica (intercetta e pendenza) su validazione del sito di destinazione + soglia rifissata localmente
for s,t in [('A','B'),('B','A')]:
    pv=P[(s,'val_on_'+t,'x')]; yv=y[idx(t,'val')]
    lr=LogisticRegression(penalty=None,max_iter=200).fit(logit(pv).reshape(-1,1),yv)
    rec=lambda p: lr.predict_proba(logit(p).reshape(-1,1))[:,1]
    thr_loc=thr_for_sens(idx(t,'val'),rec(pv))
    R['recal_%s_to_%s'%(s,t)]=full('%s->%s ric.'%(s,t),idx(t,'test'),rec(P[(s,'test_on_'+t,'x')]),thr_loc); log('recal',s,t)
    # soglia locale senza ricalibrare (stessa sensibilita' target)
    thr_raw=thr_for_sens(idx(t,'val'),pv)
    R['thrloc_%s_to_%s'%(s,t)]=alert_metrics(idx(t,'test'),P[(s,'test_on_'+t,'x')],thr_raw)
# shift: classificatore di dominio A vs B (pazienti separati) e tassi di mancanza
rng=np.random.default_rng(5)
trn=np.concatenate([rng.choice(idx(s,'train'),60000,replace=False) for s in 'AB']); tst=np.concatenate([rng.choice(idx(s,'test'),30000,replace=False) for s in 'AB'])
dom=HistGradientBoostingClassifier(max_iter=100,random_state=0).fit(X0[trn],(site[trn]=='B').astype(int))
R['domain_auroc']=float(roc_auc_score((site[tst]=='B').astype(int),dom.predict_proba(X0[tst])[:,1])); log('domain',R['domain_auroc'])
miss={}
for c in ['HR','Temp','SBP','Resp','Lactate','WBC','Creatinine','Platelets','Glucose']:
    miss[c]=[float(df[df.site==s][c].isna().mean()) for s in 'AB']
R['miss']=miss
R['stay']={s:float(df[df.site==s].groupby('pid').size().median()) for s in 'AB'}
R['age']={s:float(df[df.site==s].groupby('pid').Age.first().mean()) for s in 'AB'}
R['male']={s:float(df[df.site==s].groupby('pid').Gender.first().mean()) for s in 'AB'}
# H3: ablazione degli indicatori di tempistica, cancellazione e ritardo dei valori di laboratorio
H3={}
for s in 'AB':
    ix=idx(s,'test'); base=P[(s,'test','own')]
    H3[s]={'base':hour_metrics(y[ix],base)}
    m2,keep=models[s+'_nosince']; p2=m2.predict_proba(X0[ix][:,keep])[:,1]
    H3[s]['nosince']=hour_metrics(y[ix],p2)
    H3[s]['nosince_ci']=boot(ix,p2,hour_metrics,B=1000)
    H3[s]['base_ci']=boot(ix,base,hour_metrics,B=1000)
    sub=df.iloc[ix]
    for mp in [0.25,0.5,0.75]:
        rs=[]
        for sd in [1,2]:
            Xp=features(perturb(sub,mask_p=mp,seed=sd))[0][:,CM]; p=models[s].predict_proba(Xp)[:,1]
            rs.append(hour_metrics(y[ix],p)); 
            ps,py,_=patient_agg(ix,p); rs[-1]['pauroc']=float(roc_auc_score(py,ps))
        H3[s]['mask%.2f'%mp]={k:float(np.mean([r[k] for r in rs])) for k in rs[0]}
        log('mask',s,mp)
    for dl in [3,6]:
        Xp=features(perturb(sub,delay=dl))[0][:,CM]; p=models[s].predict_proba(Xp)[:,1]
        r=hour_metrics(y[ix],p); ps,py,_=patient_agg(ix,p); r['pauroc']=float(roc_auc_score(py,ps)); H3[s]['delay%d'%dl]=r; log('delay',s,dl)
    # strati di completezza
    nl=nlab24(sub); st={}
    for lab,(lo,hi) in {'0':(0,0),'1-4':(1,4),'5-9':(5,9),'10+':(10,99)}.items():
        m=(nl>=lo)&(nl<=hi)
        st[lab]=dict(frac=float(m.mean()),prev=float(y[ix][m].mean()),auroc=float(roc_auc_score(y[ix][m],base[m])),auprc=float(average_precision_score(y[ix][m],base[m])))
    H3[s]['strata']=st
    # mancanza osservata per i pazienti con sepsi e senza (fra le ore usate)
R['H3']=H3
R['thr']={'A':float(thrA),'B':float(thrB)}
json.dump(R,open(os.path.join(BASE,'work/out/results.json'),'w'),indent=1)
log('done')
