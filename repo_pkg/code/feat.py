import os
BASE=os.environ.get('THESIS_BASE', os.getcwd())  # cartella di lavoro con data/, work/ e results/
import numpy as np, pandas as pd
CLIN = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp','EtCO2','BaseExcess','HCO3','FiO2','pH','PaCO2','SaO2','AST','BUN','Alkalinephos','Calcium','Chloride','Creatinine','Bilirubin_direct','Glucose','Lactate','Magnesium','Phosphate','Potassium','Bilirubin_total','TroponinI','Hct','Hgb','PTT','WBC','Fibrinogen','Platelets']
LABS = CLIN[8:]          # 26 variabili di laboratorio
STATIC = ['Age','Gender','HospAdmTime','ICULOS']
def perturb(df, mask_p=0.0, delay=0, seed=0):
    """Perturba i valori di laboratorio grezzi: cancellazione casuale e ritardo di disponibilita'."""
    d = df[['pid']+CLIN+STATIC].copy()
    if delay>0:
        d[LABS] = d.groupby('pid')[LABS].shift(delay)
    if mask_p>0:
        rng = np.random.default_rng(seed)
        m = rng.random((len(d),len(LABS))) < mask_p
        v = d[LABS].to_numpy(copy=True); v[m] = np.nan; d[LABS] = v
    return d
def features(d):
    g = d.groupby('pid', sort=False)
    ff = g[CLIN].ffill()
    iculos = d['ICULOS'].to_numpy()[:,None].astype('float32')
    obs = np.where(d[CLIN].notna().to_numpy(), iculos, np.nan)
    obs = pd.DataFrame(obs, index=d.index, columns=CLIN); obs['pid']=d['pid'].values
    last = obs.groupby('pid', sort=False)[CLIN].ffill().to_numpy()
    since = (iculos - last).astype('float32')
    X = np.hstack([ff.to_numpy('float32'), since, d[STATIC].to_numpy('float32')])
    names = CLIN + ['since_'+c for c in CLIN] + STATIC
    return X, names
def nlab24(d):
    """numero di variabili di laboratorio osservate nelle ultime 24 ore (dai dati grezzi)"""
    iculos = d['ICULOS'].to_numpy()[:,None]
    obs = np.where(d[LABS].notna().to_numpy(), iculos, np.nan)
    obs = pd.DataFrame(obs, index=d.index, columns=LABS); obs['pid']=d['pid'].values
    last = obs.groupby('pid', sort=False)[LABS].ffill().to_numpy()
    return ((iculos-last)<=24).sum(1)
