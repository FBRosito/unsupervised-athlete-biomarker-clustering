import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from cmdstanpy import CmdStanModel

N,T=18,3
DATA='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
cols=['CPK pré (u/L)','CPK pós (u/L)','CPK 24h (u/L)','LDH pre (u/L)','LDH pós (u/L)','LDH 24h (u/L)']
df=pd.read_csv(DATA,usecols=cols); obs=df.loc[df.notna().all(axis=1)].to_numpy(float)
assert obs.shape[0]==N and (obs>0).all()
y=np.empty((N,T,2)); y[:,:,0]=obs[:,:3]; y[:,:,1]=obs[:,3:]; y=np.log(y)
h=hashlib.sha256(open(DATA,'rb').read()).hexdigest()
prim=json.load(open('results_reanalysis/fase04_real_primary.json'))
assert prim['data']['source_sha256']==h

m=CmdStanModel(stan_file='stan/muscle_panel.stan')
t0=time.time()
fit=m.sample(data=dict(N=N,T=T,y=y.tolist(),nu=5.0,prior_mu_mean=5.5,prior_mu_sd=1.0,
                       prior_scale_sd=0.5,lkj_eta=1.0),
             chains=8,parallel_chains=8,iter_warmup=2000,iter_sampling=2000,
             seed=20261129,show_progress=False,show_console=False)
el=time.time()-t0
idata=az.from_cmdstanpy(fit)

PAR=['mu_Pre_CK','mu_Pre_LDH','mu_Pos_CK','mu_Pos_LDH','mu_24h_CK','mu_24h_LDH',
     'scale_random_CK','scale_random_LDH','corr_random',
     'scale_resid_CK','scale_resid_LDH','corr_resid']
d=fit.draws_pd()
cl={}
for j,t in enumerate(['Pre','Pos','24h']):
    for k,mk in enumerate(['CK','LDH']): cl[f'mu_{t}_{mk}']=d[f'mu[{j+1},{k+1}]'].to_numpy()
for k,mk in enumerate(['CK','LDH']):
    cl[f'scale_random_{mk}']=d[f'scale_u[{k+1}]'].to_numpy()
    cl[f'scale_resid_{mk}']=d[f'scale_e[{k+1}]'].to_numpy()
cl['corr_random']=d['corr_random'].to_numpy(); cl['corr_resid']=d['corr_resid'].to_numpy()

sm=az.summary(idata,var_names=['mu','scale_u','scale_e','corr_random','corr_resid'],
              round_to=None)
dev=np.stack([d[f'deviation[{i+1},{t+1}]'].to_numpy() for i in range(N) for t in range(T)],axis=1)
dev_idata=az.convert_to_dataset(dev.reshape(8,-1,N*T))
dev_sm=az.summary(dev_idata,round_to=None)

nd=fit.diagnose()
divs=int(sum(fit.method_variables()['divergent__'].ravel()))
def S(a): a=np.asarray(a,float);return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)),
    'q025':float(np.quantile(a,.025)),'median':float(np.median(a)),'q975':float(np.quantile(a,.975))}
def D(a): a=np.asarray(a,float);return {'n':int(a.size),'min':float(a.min()),'q1':float(np.quantile(a,.25)),
    'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),'max':float(a.max()),'mean':float(a.mean())}
post={p:S(v) for p,v in cl.items()}
f5=float(np.sqrt(5/3))
post['implied_residual_sd_CK_nu5']=S(cl['scale_resid_CK']*f5)
post['implied_residual_sd_LDH_nu5']=S(cl['scale_resid_LDH']*f5)
devm=dev.mean(axis=0).reshape(N,T)

old=prim['posterior_population']
cmp={p:{'stan_mean':post[p]['mean'],'custom_mean':old[p]['mean'],
        'diff_in_custom_posterior_sd':(post[p]['mean']-old[p]['mean'])/old[p]['sd']}
     for p in PAR}
res={'phase':'4S_stan_port','status':'complete','created_at':datetime.now().astimezone().isoformat(),
 'purpose':'Reimplementa a especificacao da fase 4 em Stan (NUTS) substituindo o amostrador proprio, e compara os dois posteriores.',
 'data':{'source_sha256':h,'n_observed':N,'times':T,'transformation':'natural_log','imputation':'none'},
 'engine':{'backend':'CmdStan via cmdstanpy','cmdstan':'2.40.0','algorithm':'NUTS',
   'parameterisation':'non-centred random intercepts','chains':8,'warmup':2000,'sampling':2000,
   'retained_draws':16000,'seed':20261129,'elapsed_seconds':el},
 'diagnostics':{'divergences':divs,
   'max_rhat_rank_normalized_split':float(sm['r_hat'].max()),
   'min_ess_bulk':float(sm['ess_bulk'].min()),'min_ess_tail':float(sm['ess_tail'].min()),
   'max_rhat_deviation_scores':float(dev_sm['r_hat'].max()),
   'min_ess_bulk_deviation_scores':float(dev_sm['ess_bulk'].min()),
   'passes_frozen_criteria':bool(sm['r_hat'].max()<1.01 and dev_sm['r_hat'].max()<1.01
      and sm['ess_bulk'].min()>400 and dev_sm['ess_bulk'].min()>400 and divs==0)},
 'posterior_population':post,
 'agreement_with_custom_sampler':cmp,
 'individual_score_aggregate':{'definition':'posterior residual Mahalanobis magnitude; no alert threshold',
   'all_54_athlete_times_posterior_means':D(devm.ravel()),
   'maximum_per_athlete_posterior_means':D(devm.max(axis=1)),'no_individual_values_saved':True},
 'notes':['Mesmo modelo, priors e dados da fase 4; apenas o motor de amostragem mudou.',
   'Draws populacionais gravados em fase04s_stan_population_draws.npz (nao contem informacao individual).',
   'Nenhum identificador, medida ou escore individual foi gravado.']}
json.dump(res,open('results_reanalysis/fase04s_stan_port.json','w'),indent=2)
np.savez_compressed('results_reanalysis/fase04s_stan_population_draws.npz',**cl)
print('STAN: divergencias',divs,'| Rhat max',round(float(sm['r_hat'].max()),5),
      '| ESS bulk min',round(float(sm['ess_bulk'].min()),0),
      '| Rhat escores',round(float(dev_sm['r_hat'].max()),5),
      '| passa',res['diagnostics']['passes_frozen_criteria'],'| tempo',round(el,1))
print('Maior divergencia vs amostrador proprio (em DP posterior):',
      round(max(abs(v['diff_in_custom_posterior_sd']) for v in cmp.values()),4))
