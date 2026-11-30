import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from cmdstanpy import CmdStanModel
T=3; NU=5.0; F=np.sqrt(NU/(NU-2)); CONV=27.59   # 1 ug/dL = 27.59 nmol/L
t0=time.time()

# ---------- coorte propria: cortisol ug/dL -> nmol/L ----------
OWN='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
TC=['Testosterona T pré (nmol/L)','Testosterona T pós (nmol/L)','Testosterona 24h (nmol/L)']
CC=['Cortisol pre (u/L)','Cortisol pós (ug/dL)','Cortisol 24h']
def num(s): return pd.to_numeric(s.astype(str).str.replace(',','.',regex=False),errors='coerce')
raw=pd.read_csv(OWN,usecols=TC+CC); d=pd.DataFrame({c:num(raw[c]) for c in TC+CC})
o=d.loc[d.notna().all(axis=1)].to_numpy(float); No=len(o)
testo_o=o[:,:3]; cort_o=o[:,3:]*CONV                 # nmol/L
yo=np.empty((No,T,2)); yo[:,:,0]=np.log(testo_o); yo[:,:,1]=np.log(cort_o)
own_hash=hashlib.sha256(open(OWN,'rb').read()).hexdigest()

# ---------- coorte externa: ja em nmol/L ----------
EXT='external_validation/metabolites_external_cohort.csv'
df=pd.read_csv(EXT); sub=df[df.Timepoint.isin(['T1','T2','T3'])]
te=sub.pivot(index='ID',columns='Timepoint',values='TotalTestosterone').apply(pd.to_numeric,errors='coerce')[['T1','T2','T3']]
co=sub.pivot(index='ID',columns='Timepoint',values='Cortisol').apply(pd.to_numeric,errors='coerce')[['T1','T2','T3']]
assert te.notna().all().all() and co.notna().all().all() and (te>0).all().all() and (co>0).all().all()
Ne=len(te); ye=np.empty((Ne,T,2)); ye[:,:,0]=np.log(te.to_numpy()); ye[:,:,1]=np.log(co.to_numpy())
ext_hash=hashlib.sha256(open(EXT,'rb').read()).hexdigest()

m=CmdStanModel(stan_file='stan/muscle_panel.stan')
def S(a): a=np.asarray(a,float);return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)),
    'q025':float(np.quantile(a,.025)),'median':float(np.median(a)),'q975':float(np.quantile(a,.975))}
def D(a): a=np.asarray(a,float);return {'n':int(a.size),'min':float(a.min()),'q1':float(np.quantile(a,.25)),
    'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),'max':float(a.max()),'mean':float(a.mean())}

def fit(y,mu_m,seed):
    f=m.sample(data=dict(N=len(y),T=T,y=y.tolist(),nu=NU,prior_mu_mean=mu_m,prior_mu_sd=2.0,
        prior_scale_sd=0.5,lkj_eta=1.0),chains=8,parallel_chains=8,iter_warmup=2000,
        iter_sampling=2000,seed=seed,show_progress=False)
    d=f.draws_pd(); g=lambda k: d[k].to_numpy()
    su=[g('scale_u[1]'),g('scale_u[2]')]; se=[g('scale_e[1]'),g('scale_e[2]')]
    sh=[100*su[k]**2/(su[k]**2+(se[k]*F)**2) for k in (0,1)]
    post={}
    for j,t in enumerate(['Pre','Pos','24h']):
        for k,mk in enumerate(['Testo','Cort']): post[f'mu_{t}_{mk}']=S(d[f'mu[{j+1},{k+1}]'].to_numpy())
    for k,mk in enumerate(['Testo','Cort']):
        post[f'scale_random_{mk}']=S(su[k]); post[f'scale_resid_{mk}']=S(se[k])
    post['corr_random']=S(g('corr_random')); post['corr_resid']=S(g('corr_resid'))
    rh=max(float(az.rhat(v.reshape(8,2000))) for v in su+se+[g('corr_random'),g('corr_resid')])
    es=min(float(az.ess(v.reshape(8,2000))) for v in su+se)
    return dict(post=post,share={'Testosterone':S(sh[0]),'Cortisol':S(sh[1])},
      div=int(f.method_variables()['divergent__'].sum()),rhat=rh,ess=es,
      share_raw=(sh[0],sh[1]))

fo=fit(yo,5.0,701); print(f"propria   Testo%={fo['share']['Testosterone']['mean']:.1f} Cort%={fo['share']['Cortisol']['mean']:.1f} div={fo['div']} t={time.time()-t0:.0f}s",flush=True)
fe=fit(ye,5.0,702); print(f"externa   Testo%={fe['share']['Testosterone']['mean']:.1f} Cort%={fe['share']['Cortisol']['mean']:.1f} div={fe['div']} t={time.time()-t0:.0f}s",flush=True)

# ---------- razao T:C, fracao adimensional, ambos nmol/L (analise complementar) ----------
tc_o=testo_o/cort_o; tc_e=te.to_numpy()/co.to_numpy()
def tcblock(r,lab):
    return {'cohort':lab,'definition':'testosterone/cortisol, dimensionless fraction, both in nmol/L',
      'by_timepoint':{t:D(r[:,j]) for j,t in enumerate(['Pre','Pos','24h'])},
      'pooled':D(r.ravel())}

res={'phase':'6B_secondary_panel_external_and_TC_ratio','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),
 'unit_resolution':{'own_cohort_cortisol':'ug/dL, confirmed by the data owner (author), not by a laboratory document',
   'conversion_applied':'1 ug/dL = 27.59 nmol/L','external_cohort_cortisol':'nmol/L as supplied',
   'testosterone_both_cohorts':'nmol/L','note':'This resolves the pending unit flagged in the data audit; provenance is author confirmation, which is weaker than a laboratory record and is declared as such.'},
 'own_cohort':{'sha256':own_hash,'n':No,'divergences':fo['div'],'max_rhat':fo['rhat'],'min_ess':fo['ess'],
   'posterior_population':fo['post'],'between_athlete_share_pct':fo['share']},
 'external_cohort':{'sha256':ext_hash,'n':Ne,'divergences':fe['div'],'max_rhat':fe['rhat'],'min_ess':fe['ess'],
   'posterior_population':fe['post'],'between_athlete_share_pct':fe['share'],
   'timepoints':{'Pre':'T1','Pos':'T2','24h':'T3'}},
 'replication_check':{
   'Testosterone':{'own':fo['share']['Testosterone']['mean'],'external':fe['share']['Testosterone']['mean'],
     'own_in_external_CI':bool(fe['share']['Testosterone']['q025']<=fo['share']['Testosterone']['mean']<=fe['share']['Testosterone']['q975']),
     'external_in_own_CI':bool(fo['share']['Testosterone']['q025']<=fe['share']['Testosterone']['mean']<=fo['share']['Testosterone']['q975'])},
   'Cortisol':{'own':fo['share']['Cortisol']['mean'],'external':fe['share']['Cortisol']['mean'],
     'own_in_external_CI':bool(fe['share']['Cortisol']['q025']<=fo['share']['Cortisol']['mean']<=fe['share']['Cortisol']['q975']),
     'external_in_own_CI':bool(fo['share']['Cortisol']['q025']<=fe['share']['Cortisol']['mean']<=fo['share']['Cortisol']['q975'])}},
 'TC_ratio_complementary':{'own':tcblock(tc_o,'own'),'external':tcblock(tc_e,'external'),
   'caveat':'Derived complementary measure, not a third independent marker (plan section 5). Cortisol is strongly time-of-day dependent and sampling clock time was not harmonised between cohorts; absolute T:C levels are therefore not directly comparable.'},
 'notes':['Secondary panel is exploratory, per the plan.','No injury outcome.',
   'No identifiers, individual measurements or individual scores saved.'],
 'elapsed_seconds':time.time()-t0}
json.dump(res,open('results_reanalysis/fase06b_secondary_external.json','w'),indent=2)
print('CONCLUIDO',round(time.time()-t0,1),'s')
