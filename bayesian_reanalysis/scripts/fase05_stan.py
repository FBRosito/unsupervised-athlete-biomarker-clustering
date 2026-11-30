import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from scipy.stats import spearmanr
from cmdstanpy import CmdStanModel

N,T=18,3
DATA='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
def num(s): return pd.to_numeric(s.astype(str).str.replace(',','.',regex=False),errors='coerce')
def load(cols):
    raw=pd.read_csv(DATA,usecols=cols); d=pd.DataFrame({c:num(raw[c]) for c in cols})
    o=d.loc[d.notna().all(axis=1)].to_numpy(float)
    assert o.shape[0]==N and (o>0).all(), f'{o.shape[0]} completos / positivos={bool((o>0).all())}'
    y=np.empty((N,T,2)); y[:,:,0]=o[:,:3]; y[:,:,1]=o[:,3:]; return np.log(y)
MUS=['CPK pré (u/L)','CPK pós (u/L)','CPK 24h (u/L)','LDH pre (u/L)','LDH pós (u/L)','LDH 24h (u/L)']
NEU=['Testosterona T pré (nmol/L)','Testosterona T pós (nmol/L)','Testosterona 24h (nmol/L)',
     'Cortisol pre (u/L)','Cortisol pós (ug/dL)','Cortisol 24h']
y_mus=load(MUS); y_neu=load(NEU)
h=hashlib.sha256(open(DATA,'rb').read()).hexdigest()
assert json.load(open('results_reanalysis/fase04_real_primary.json'))['data']['source_sha256']==h

mhn=CmdStanModel(stan_file='stan/muscle_panel.stan')
miw=CmdStanModel(stan_file='stan/muscle_panel_iw.stan')

def fit_hn(y,nu,sc,eta,mu_m,mu_s,seed):
    return mhn.sample(data=dict(N=N,T=T,y=y.tolist(),nu=nu,prior_mu_mean=mu_m,prior_mu_sd=mu_s,
        prior_scale_sd=sc,lkj_eta=eta),chains=8,parallel_chains=8,iter_warmup=2000,
        iter_sampling=2000,seed=seed,show_progress=False)
def fit_iw(y,nu,mu_m,mu_s,seed):
    return miw.sample(data=dict(N=N,T=T,y=y.tolist(),nu=nu,prior_mu_mean=mu_m,prior_mu_sd=mu_s,
        iw_df=5.0,iw_scale_diag=2*0.3**2),chains=8,parallel_chains=8,iter_warmup=2000,
        iter_sampling=2000,seed=seed,show_progress=False)

def extract(fit,iw=False):
    d=fit.draws_pd(); c={}
    for j,t in enumerate(['Pre','Pos','24h']):
        for k,m in enumerate(['1','2']): c[f'mu_{t}_{m}']=d[f'mu[{j+1},{k+1}]'].to_numpy()
    if iw:
        for k,m in enumerate(['1','2']):
            c[f'scale_random_{m}']=d[f'scale_random_{k+1}'].to_numpy()
            c[f'scale_resid_{m}']=d[f'scale_resid_{k+1}'].to_numpy()
    else:
        for k,m in enumerate(['1','2']):
            c[f'scale_random_{m}']=d[f'scale_u[{k+1}]'].to_numpy()
            c[f'scale_resid_{m}']=d[f'scale_e[{k+1}]'].to_numpy()
    c['corr_random']=d['corr_random'].to_numpy(); c['corr_resid']=d['corr_resid'].to_numpy()
    dev=np.stack([d[f'deviation[{i+1},{t+1}]'].to_numpy() for i in range(N) for t in range(T)],axis=1)
    return c,dev
def diag(c,dev,fit):
    rh=[float(az.rhat(v.reshape(8,2000))) for v in c.values()]
    es=[float(az.ess(v.reshape(8,2000))) for v in c.values()]
    dr=[float(az.rhat(dev[:,j].reshape(8,2000))) for j in range(dev.shape[1])]
    de=[float(az.ess(dev[:,j].reshape(8,2000))) for j in range(dev.shape[1])]
    dv=int(fit.method_variables()['divergent__'].sum())
    return {'divergences':dv,'max_rhat_population':max(rh),'min_ess_population':min(es),
            'max_rhat_deviation_scores':max(dr),'min_ess_deviation_scores':min(de),
            'passes_frozen_criteria':bool(max(rh)<1.01 and max(dr)<1.01 and min(es)>400 and min(de)>400 and dv==0)}
def S(a): a=np.asarray(a,float);return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)),
    'q025':float(np.quantile(a,.025)),'median':float(np.median(a)),'q975':float(np.quantile(a,.975))}
def D(a): a=np.asarray(a,float);return {'n':int(a.size),'min':float(a.min()),'q1':float(np.quantile(a,.25)),
    'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),'max':float(a.max()),'mean':float(a.mean())}

t0=time.time(); out={}; devs={}
SPECS=[('primary',dict(nu=5.,sc=.5,eta=1.),11),('nu_3',dict(nu=3.,sc=.5,eta=1.),12),
       ('nu_8',dict(nu=8.,sc=.5,eta=1.),13),('regularizing_priors',dict(nu=5.,sc=.3,eta=2.),14)]
for name,sp,sd in SPECS:
    f=fit_hn(y_mus,sp['nu'],sp['sc'],sp['eta'],5.5,1.0,20261129+sd)
    c,dev=extract(f); out[name]={'diagnostics':diag(c,dev,f),'posterior':{k:S(v) for k,v in c.items()}}
    devs[name]=dev.mean(axis=0).reshape(N,T)
    print(name,out[name]['diagnostics']['passes_frozen_criteria'],
          'div',out[name]['diagnostics']['divergences'],
          'Rhat',round(out[name]['diagnostics']['max_rhat_population'],5),
          't',round(time.time()-t0,1),flush=True)
f=fit_iw(y_mus,5.,5.5,1.0,20261129+15)
c,dev=extract(f,iw=True); out['inverse_wishart']={'diagnostics':diag(c,dev,f),'posterior':{k:S(v) for k,v in c.items()}}
devs['inverse_wishart']=dev.mean(axis=0).reshape(N,T)
print('inverse_wishart',out['inverse_wishart']['diagnostics']['passes_frozen_criteria'],
      'div',out['inverse_wishart']['diagnostics']['divergences'],'t',round(time.time()-t0,1),flush=True)

base=devs['primary']; rank={}
for k,m in devs.items():
    if k=='primary': continue
    rank[k]={'spearman_all_54':float(spearmanr(base.ravel(),m.ravel()).statistic),
             'spearman_18_maxima':float(spearmanr(base.max(1),m.max(1)).statistic),
             'top3_overlap':int(len(set(np.argsort(base.max(1))[-3:])&set(np.argsort(m.max(1))[-3:]))),
             'same_highest_athlete':bool(int(np.argmax(base.max(1)))==int(np.argmax(m.max(1))))}

fn=fit_hn(y_neu,5.,.5,1.,2.5,2.0,20261129+21)
cn,dn=extract(fn); neu={'diagnostics':diag(cn,dn,fn),'posterior':{k:S(v) for k,v in cn.items()},
  'individual_score_aggregate':{'all_54':D(dn.mean(axis=0)),'max_per_athlete':D(dn.mean(axis=0).reshape(N,T).max(1)),
   'no_individual_values_saved':True}}
print('painel secundario',neu['diagnostics']['passes_frozen_criteria'],
      'div',neu['diagnostics']['divergences'],'t',round(time.time()-t0,1),flush=True)

res={'phase':'5_stan_sensitivity_rank_and_secondary','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),'data_source_sha256':h,
 'engine':{'backend':'CmdStan 2.40.0 via cmdstanpy','algorithm':'NUTS','chains':8,
   'warmup':2000,'sampling':2000,'retained_draws':16000},
 'muscle_panel':{'marker_1':'CK','marker_2':'LDH','specifications':out,
   'rank_stability_vs_primary':rank},
 'secondary_panel':{'marker_1':'Testosterone','marker_2':'Cortisol (unit unconfirmed)',
   'fixed_effect_prior':'Normal(2.5,2.0^2)',
   'fixed_effect_prior_rationale':'centred on published adult-male reference ranges, deliberately wide to stay uninformative under the unconfirmed cortisol unit; not derived from this cohort',
   **neu},
 'notes':['Todas as variantes reajustadas em Stan; especificacoes identicas as da fase 4.',
   'Razao T:C nao calculada: exige ambos os hormonios em nmol/L, bloqueado pela unidade do cortisol.',
   'Nenhum identificador, medida ou escore individual gravado.'],
 'elapsed_seconds':time.time()-t0}
json.dump(res,open('results_reanalysis/fase05_stan_sensitivity.json','w'),indent=2)
print('CONCLUIDO',round(time.time()-t0,1),'s')
