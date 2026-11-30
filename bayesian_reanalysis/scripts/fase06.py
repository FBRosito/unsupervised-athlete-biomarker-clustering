import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from cmdstanpy import CmdStanModel
T=3; NU=5.0; F=np.sqrt(NU/(NU-2))
t0=time.time()

# ---------- coorte externa: T1->Pre, T2->Pos, T3->24h ----------
EXT='external_validation/metabolites_external_cohort.csv'
df=pd.read_csv(EXT); sub=df[df.Timepoint.isin(['T1','T2','T3'])]
ck=sub.pivot(index='ID',columns='Timepoint',values='CK').apply(pd.to_numeric,errors='coerce')[['T1','T2','T3']]
ldh=sub.pivot(index='ID',columns='Timepoint',values='LDH').apply(pd.to_numeric,errors='coerce')[['T1','T2','T3']]
assert ck.notna().all().all() and ldh.notna().all().all() and (ck>0).all().all() and (ldh>0).all().all()
Ne=len(ck); ye=np.empty((Ne,T,2)); ye[:,:,0]=np.log(ck.to_numpy()); ye[:,:,1]=np.log(ldh.to_numpy())
ext_hash=hashlib.sha256(open(EXT,'rb').read()).hexdigest()

# ---------- posterior da coorte propria (Stan) ----------
dr=np.load('results_reanalysis/fase04s_stan_population_draws.npz')
K=len(dr['mu_Pre_CK'])
mu_d=np.stack([np.stack([dr[f'mu_{t}_{m}'] for m in ['CK','LDH']],axis=1) for t in ['Pre','Pos','24h']],axis=1) # (K,T,2)
su=np.stack([dr['scale_random_CK'],dr['scale_random_LDH']],axis=1); ru=dr['corr_random']
se=np.stack([dr['scale_resid_CK'],dr['scale_resid_LDH']],axis=1); re_=dr['corr_resid']
def cov(s,r): 
    return np.array([[s[0]**2,r*s[0]*s[1]],[r*s[0]*s[1],s[1]**2]])

def D(a): a=np.asarray(a,float);return {'n':int(a.size),'min':float(a.min()),'q1':float(np.quantile(a,.25)),
    'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),'max':float(a.max()),'mean':float(a.mean())}
def S(a): a=np.asarray(a,float);return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)),
    'q025':float(np.quantile(a,.025)),'median':float(np.median(a)),'q975':float(np.quantile(a,.975))}

# ===== (A1) PPC: o modelo da coorte propria gera dados como os da externa? =====
rng=np.random.default_rng(20261129); R=4000
stats=np.empty((R,T,2,4))
for r in range(R):
    j=rng.integers(0,K); U=cov(su[j],ru[j]); E=cov(se[j],re_[j])
    un=rng.multivariate_normal(np.zeros(2),U,Ne); lam=rng.gamma(NU/2,2/NU,(Ne,T))
    yr=np.empty((Ne,T,2))
    for i in range(Ne):
        for t in range(T): yr[i,t]=mu_d[j,t]+un[i]+rng.multivariate_normal(np.zeros(2),E/lam[i,t])
    for t in range(T):
        for b in range(2):
            v=yr[:,t,b]; stats[r,t,b]=[v.mean(),v.std(ddof=1),v.min(),v.max()]
ppc={}; within=0
for t,tn in enumerate(['Pre','Pos','24h']):
    for b,bn in enumerate(['CK','LDH']):
        obs=[ye[:,t,b].mean(),ye[:,t,b].std(ddof=1),ye[:,t,b].min(),ye[:,t,b].max()]
        for s,sn in enumerate(['mean','sd','min','max']):
            col=stats[:,t,b,s]; lo,hi=np.quantile(col,[.025,.975]); ok=bool(lo<=obs[s]<=hi); within+=ok
            ppc[f'{bn}_{tn}_{sn}']={'observed':float(obs[s]),'q025':float(lo),'q975':float(hi),
                'within_95':ok,'percentile_of_observed':float(100*(col<obs[s]).mean())}
print(f'(A1) PPC transportabilidade: {within}/24 dentro do IC95  t={time.time()-t0:.0f}s',flush=True)

# ===== (A2) escores externos com parametros populacionais FIXOS =====
mfix=CmdStanModel(stan_file='stan/apply_fixed_population.stan')
fa=mfix.sample(data=dict(N=Ne,T=T,y=ye.tolist(),nu=NU,
    mu_fixed=mu_d.mean(axis=0).tolist(),
    Sigma_u_fixed=cov(su.mean(axis=0),ru.mean()).tolist(),
    Sigma_e_fixed=cov(se.mean(axis=0),re_.mean()).tolist()),
    chains=8,parallel_chains=8,iter_warmup=1500,iter_sampling=1500,seed=606,show_progress=False)
da=fa.draws_pd()
dev_e=np.stack([da[f'deviation[{i+1},{t+1}]'].to_numpy() for i in range(Ne) for t in range(T)],axis=1)
dev_em=dev_e.mean(axis=0).reshape(Ne,T)
own=json.load(open('results_reanalysis/fase04s_stan_port.json'))['individual_score_aggregate']
print(f'(A2) escores externos (param. fixos): mediana={np.median(dev_em):.3f} max={dev_em.max():.3f} div={int(fa.method_variables()["divergent__"].sum())}',flush=True)

# ===== (B) reajuste independente da externa (sensibilidade declarada) =====
mhn=CmdStanModel(stan_file='stan/muscle_panel.stan')
fb=mhn.sample(data=dict(N=Ne,T=T,y=ye.tolist(),nu=NU,prior_mu_mean=5.5,prior_mu_sd=1.0,
    prior_scale_sd=0.5,lkj_eta=1.0),chains=8,parallel_chains=8,iter_warmup=2000,
    iter_sampling=2000,seed=607,show_progress=False)
db=fb.draws_pd()
g=lambda k: db[k].to_numpy()
exsu=[g('scale_u[1]'),g('scale_u[2]')]; exse=[g('scale_e[1]'),g('scale_e[2]')]
share=[100*exsu[k]**2/(exsu[k]**2+(exse[k]*F)**2) for k in (0,1)]
post_b={}
for j,t in enumerate(['Pre','Pos','24h']):
    for k,m in enumerate(['CK','LDH']): post_b[f'mu_{t}_{m}']=S(db[f'mu[{j+1},{k+1}]'].to_numpy())
for k,m in enumerate(['CK','LDH']):
    post_b[f'scale_random_{m}']=S(exsu[k]); post_b[f'scale_resid_{m}']=S(exse[k])
post_b['corr_random']=S(g('corr_random')); post_b['corr_resid']=S(g('corr_resid'))
rhb=[float(az.rhat(v.reshape(8,2000))) for v in [exsu[0],exsu[1],exse[0],exse[1],g('corr_random'),g('corr_resid')]]
ownshare={'CK':80.7,'LDH':24.9}
print(f'(B) reajuste externo: CK%={share[0].mean():.1f} LDH%={share[1].mean():.1f} '
      f'div={int(fb.method_variables()["divergent__"].sum())} Rhat={max(rhb):.5f}',flush=True)

geo={}
for j,t in enumerate(['Pre','Pos','24h']):
    for k,m in enumerate(['CK','LDH']): geo[f'{m}_{t}']=S(np.exp(db[f'mu[{j+1},{k+1}]'].to_numpy()))

res={'phase':'6_external_validation','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),
 'external_cohort':{'source':'Du et al. 2026, Metabolites 16(6):370, Table S1','sha256':ext_hash,
   'n':Ne,'timepoints_used':{'Pre':'T1 (60 min pre-match)','Pos':'T2 (10-15 min post)','24h':'T3 (24 h post)'},
   'markers':['CK','LDH'],'missing':0,'transformation':'natural_log'},
 'A1_transportability_posterior_predictive':{'description':
   'Own-cohort posterior used to generate replicate cohorts of the same size; external observed statistics compared to the 95% predictive intervals. No parameter estimated from the external data.',
   'replicates':R,'statistics_within_95':int(within),'total_statistics':24,'checks':ppc},
 'A2_external_scores_fixed_population':{'description':
   'Deviation scores for external athletes with mu, Sigma_u and Sigma_e fixed at the own-cohort posterior means; only individual intercepts inferred. No population parameter re-estimated.',
   'divergences':int(fa.method_variables()['divergent__'].sum()),
   'all_66_athlete_times':D(dev_em.ravel()),'maximum_per_athlete':D(dev_em.max(axis=1)),
   'own_cohort_reference_all_54':own['all_54_athlete_times_posterior_means'],
   'caveat':'Population parameters fixed at posterior means; their uncertainty is not propagated here.',
   'no_individual_values_saved':True},
 'B_independent_refit_sensitivity':{'description':
   'Declared sensitivity, not the principal evaluation: the external cohort refitted from scratch with the same specification, to test whether the variance partition replicates.',
   'divergences':int(fb.method_variables()['divergent__'].sum()),'max_rhat':max(rhb),
   'posterior_population':post_b,'posterior_geometric_mean_U_L':geo,
   'between_athlete_share_pct':{'CK':S(share[0]),'LDH':S(share[1])},
   'own_cohort_share_pct':ownshare,
   'ck_exceeds_ldh_in_pct_of_draws':float(100*(share[0]>share[1]).mean())},
 'notes':['Principal evaluation applies the own-cohort model without re-estimation (plan section 11).',
   'The independent refit is reported as a clearly identified sensitivity.',
   'Elite male cohort versus amateur male cohort: population differs; transport is analytical, not physiological equivalence.',
   'No injury outcome in either cohort.',
   'No individual identifiers, measurements or scores saved.'],
 'elapsed_seconds':time.time()-t0}
json.dump(res,open('results_reanalysis/fase06_external_validation.json','w'),indent=2)
print('CONCLUIDO',round(time.time()-t0,1),'s')
