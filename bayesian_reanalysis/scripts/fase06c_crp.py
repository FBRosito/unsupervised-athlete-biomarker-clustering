import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from cmdstanpy import CmdStanModel
T=3; NU=5.0; LOQ=0.05; F=np.sqrt(NU/(NU-2)); t0=time.time()
DATA='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
C=['PCR pré (mg/L)','PCR pós (mg/L)','PCR 24h pós (mg/L)']
M=['CPK pré (u/L)','CPK pós (u/L)','CPK 24h (u/L)']
def num(s): return pd.to_numeric(s.astype(str).str.replace(',','.',regex=False),errors='coerce')
raw=pd.read_csv(DATA,usecols=C+M); d=pd.DataFrame({c:num(raw[c]) for c in C+M})
keep=d[C].notna().all(axis=1)
assert bool((keep==d[M].notna().all(axis=1)).all()), 'conjuntos de completos diferem entre CRP e CK'
o=d.loc[keep,C].to_numpy(float); N=len(o)
assert (o>=LOQ).all(), 'ha valor abaixo do LOQ declarado'
cens=(o<=LOQ).astype(int); y=np.log(o)
h=hashlib.sha256(open(DATA,'rb').read()).hexdigest()
print(f'n={N}  censurados por tempo: {cens.sum(axis=0).tolist()} de {N}',flush=True)

m=CmdStanModel(stan_file='stan/crp_censored.stan')
def S(a): a=np.asarray(a,float);return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)),
    'q025':float(np.quantile(a,.025)),'median':float(np.median(a)),'q975':float(np.quantile(a,.975))}
def run(cen,lab,seed):
    f=m.sample(data=dict(N=N,T=T,y=y.tolist(),censored=cen.tolist(),log_loq=float(np.log(LOQ)),
        nu=NU,prior_mu_mean=0.0,prior_mu_sd=2.0,prior_scale_sd=1.0),
        chains=8,parallel_chains=8,iter_warmup=2000,iter_sampling=2000,seed=seed,show_progress=False)
    dd=f.draws_pd(); g=lambda k: dd[k].to_numpy()
    post={f'mu_{t}':S(g(f'mu[{j+1}]')) for j,t in enumerate(['Pre','Pos','24h'])}
    post['scale_random']=S(g('scale_u')); post['scale_resid']=S(g('scale_e'))
    post['implied_resid_sd']=S(g('implied_resid_sd'))
    sh=g('between_share_pct')
    rh=max(float(az.rhat(g(k).reshape(8,2000))) for k in ['scale_u','scale_e','mu[1]','mu[2]','mu[3]'])
    es=min(float(az.ess(g(k).reshape(8,2000))) for k in ['scale_u','scale_e'])
    geo={f'{t}_mg_L':S(np.exp(g(f'mu[{j+1}]'))) for j,t in enumerate(['Pre','Pos','24h'])}
    print(f"{lab}: entre-atletas={sh.mean():.1f}% [{np.quantile(sh,.025):.1f},{np.quantile(sh,.975):.1f}] "
          f"div={int(f.method_variables()['divergent__'].sum())} Rhat={rh:.5f}",flush=True)
    return dict(posterior=post,between_share_pct=S(sh),geometric_mean=geo,
        divergences=int(f.method_variables()['divergent__'].sum()),max_rhat=rh,min_ess=es,
        share_raw=sh)

cen_true=run(cens,'COM censura (correto)',801)
cen_none=run(np.zeros_like(cens),'SEM censura (incorreto)',802)

a=cen_true['share_raw']; b=cen_none['share_raw']
res={'phase':'6C_crp_censored_sensitivity','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),'data_source_sha256':h,
 'loq':{'value_mg_L':LOQ,'provenance':'confirmed by the author against the laboratory reports',
   'independent_data_support':{'n_at_floor_by_timepoint':cens.sum(axis=0).tolist(),'n_athletes':N,
     'no_value_below_floor':True,
     'pattern':'10/18 at the floor pre-match, 8/18 post-match, 1/18 at 24 h - consistent with a detection limit plus a genuine post-match inflammatory rise, not with a coincidence'},
   'note':'The "<" notation is not preserved in the CSV; below-LOQ results were entered as the floor value itself.'},
 'role':'Sensitivity analysis only (plan section 5). CRP is not part of the primary muscle panel.',
 'with_censoring':{k:v for k,v in cen_true.items() if k!='share_raw'},
 'without_censoring_incorrect':{k:v for k,v in cen_none.items() if k!='share_raw'},
 'effect_of_ignoring_censoring':{
   'between_share_pct_with':float(a.mean()),'between_share_pct_without':float(b.mean()),
   'difference_pp':float(b.mean()-a.mean()),
   'residual_scale_with':cen_true['posterior']['scale_resid']['mean'],
   'residual_scale_without':cen_none['posterior']['scale_resid']['mean'],
   'interpretation':'Treating floor readings as measured concentrations understates residual variability and distorts the variance partition. This is the same mechanism that produced the CRP artefact in the earlier manuscript, where 13 of 14 flagged athletes were floor-censored or missing.'},
 'notes':['Left-censored Student-t likelihood at the assay quantification limit.',
   'Univariate: CRP alone, as a sensitivity analysis; not combined with the primary panel.',
   'Four athletes with no CRP data excluded, the same four excluded from the muscle panel.',
   'No identifiers, individual measurements or individual scores saved.'],
 'elapsed_seconds':time.time()-t0}
json.dump(res,open('results_reanalysis/fase06c_crp_censored.json','w'),indent=2)
print('CONCLUIDO',round(time.time()-t0,1),'s')
