import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from scipy.stats import spearmanr
from cmdstanpy import CmdStanModel
T=3; NU=5.0; F=np.sqrt(NU/(NU-2)); t0=time.time()
OWN='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
EXT='external_validation/metabolites_external_cohort.csv'
def num(s): return pd.to_numeric(s.astype(str).str.replace(',','.',regex=False),errors='coerce')

# ---------- dados ----------
MUS=['CPK pré (u/L)','CPK pós (u/L)','CPK 24h (u/L)','LDH pre (u/L)','LDH pós (u/L)','LDH 24h (u/L)']
NEU=['Testosterona T pré (nmol/L)','Testosterona T pós (nmol/L)','Testosterona 24h (nmol/L)',
     'Cortisol pre (u/L)','Cortisol pós (ug/dL)','Cortisol 24h']
def own_panel(cols,conv2=1.0):
    raw=pd.read_csv(OWN,usecols=cols); d=pd.DataFrame({c:num(raw[c]) for c in cols})
    o=d.loc[d.notna().all(axis=1)].to_numpy(float)
    y=np.empty((len(o),T,2)); y[:,:,0]=o[:,:3]; y[:,:,1]=o[:,3:]*conv2
    return np.log(y)
y_own_mus=own_panel(MUS); y_own_neu=own_panel(NEU,27.59)

df=pd.read_csv(EXT); sub=df[df.Timepoint.isin(['T1','T2','T3'])]
def piv(c): return sub.pivot(index='ID',columns='Timepoint',values=c).apply(pd.to_numeric,errors='coerce')[['T1','T2','T3']]
ck,ldh,te,co=piv('CK'),piv('LDH'),piv('TotalTestosterone'),piv('Cortisol')

# CRITERIO DE IMPLAUSIBILIDADE, declarado antes do ajuste:
# a cinetica estabelecida da CK apos partida tem pico em ~24h e meia-vida ~1,5 dias;
# uma queda >50% do pos-jogo para 24h contradiz essa cinetica e indica erro de dado.
drop=ck['T3']/ck['T2']; implausible=sorted(drop[drop<0.5].index.tolist())
def ext_y(a,b,idx): 
    y=np.empty((len(idx),T,2)); y[:,:,0]=np.log(a.loc[idx].to_numpy()); y[:,:,1]=np.log(b.loc[idx].to_numpy()); return y
keep=[i for i in ck.index if i not in implausible]
y_ext_mus=ext_y(ck,ldh,ck.index.tolist()); y_ext_mus_cl=ext_y(ck,ldh,keep)
y_ext_neu=ext_y(te,co,te.index.tolist())

m=CmdStanModel(stan_file='stan/muscle_panel.stan')
def fit(y,mu_m,seed):
    return m.sample(data=dict(N=len(y),T=T,y=y.tolist(),nu=NU,prior_mu_mean=mu_m,prior_mu_sd=(1.0 if mu_m==5.5 else 2.0),
        prior_scale_sd=0.5,lkj_eta=1.0),chains=8,parallel_chains=8,iter_warmup=2000,
        iter_sampling=2000,seed=seed,show_progress=False)

# ---------- ESTIMADOR UNICO: S calculado em CADA draw ----------
def shares(f,names):
    d=f.draws_pd(); g=lambda k:d[k].to_numpy(); out={}
    for k,nm in enumerate(names):
        su=g(f'scale_u[{k+1}]'); se=g(f'scale_e[{k+1}]')
        out[nm]=dict(S=100*su**2/(su**2+(se*F)**2), su=su, se=se)
    return out,d
def summ(x): 
    x=np.asarray(x,float)
    return {'mean':float(x.mean()),'median':float(np.median(x)),
            'q025':float(np.quantile(x,.025)),'q975':float(np.quantile(x,.975))}
def diag(f,d,keys):
    rh=max(float(az.rhat(d[k].to_numpy().reshape(8,2000))) for k in keys)
    es=min(float(az.ess(d[k].to_numpy().reshape(8,2000))) for k in keys)
    return {'divergences':int(f.method_variables()['divergent__'].sum()),
            'max_rhat':rh,'min_ess':es,
            'meets_frozen_criteria':bool(rh<1.01 and es>400 and int(f.method_variables()['divergent__'].sum())==0)}
KEYS=['scale_u[1]','scale_u[2]','scale_e[1]','scale_e[2]','corr_random','corr_resid']

runs={}
for lab,y,mu,sd,names in [
    ('own_muscle',y_own_mus,5.5,11,['CK','LDH']),
    ('external_muscle',y_ext_mus,5.5,12,['CK','LDH']),
    ('external_muscle_audited',y_ext_mus_cl,5.5,13,['CK','LDH']),
    ('own_neuroendocrine',y_own_neu,2.5,14,['Testosterone','Cortisol']),
    ('external_neuroendocrine',y_ext_neu,2.5,15,['Testosterone','Cortisol'])]:
    f=fit(y,mu,20261130+sd); s,d=shares(f,names)
    runs[lab]={'n':len(y),'markers':names,'diagnostics':diag(f,d,KEYS),
               'share_pct':{k:summ(v['S']) for k,v in s.items()},
               'scales':{k:{'between':summ(v['su']),'residual':summ(v['se'])} for k,v in s.items()},
               '_raw':s}
    print(f"{lab:26s} n={len(y):2d} "+"  ".join(f"{k}={summ(v['S'])['mean']:.1f}%[{summ(v['S'])['q025']:.0f},{summ(v['S'])['q975']:.0f}]" for k,v in s.items())
          +f"  div={runs[lab]['diagnostics']['divergences']}",flush=True)

# ---------- contrastes posteriores (substituem 'nao sobreposicao de IC') ----------
def contrast(a,b):
    x,y=np.asarray(a),np.asarray(b); n=min(len(x),len(y))
    diff=y[:n]-x[:n]
    return {'difference_pp':summ(diff),'prob_external_exceeds_own':float((diff>0).mean())}
ctr={}
for mk in ['CK','LDH']:
    for ext in ['external_muscle','external_muscle_audited']:
        ctr[f'{mk}_own_vs_{ext}']=contrast(runs['own_muscle']['_raw'][mk]['S'],runs[ext]['_raw'][mk]['S'])
for mk in ['Testosterone','Cortisol']:
    ctr[f'{mk}_own_vs_external']=contrast(runs['own_neuroendocrine']['_raw'][mk]['S'],
                                          runs['external_neuroendocrine']['_raw'][mk]['S'])
# CK > LDH dentro de cada coorte
within={}
for lab in ['own_muscle','external_muscle','external_muscle_audited']:
    a=runs[lab]['_raw']['CK']['S']; b=runs[lab]['_raw']['LDH']['S']
    within[lab]={'prob_CK_exceeds_LDH':float((a>b).mean()),'difference_pp':summ(a-b)}

# ---------- decomposicao COM incerteza, em log-odds ----------
dec={}
for mk in ['CK','LDH']:
    o=runs['own_muscle']['_raw'][mk]; e=runs['external_muscle_audited']['_raw'][mk]
    n=min(len(o['su']),len(e['su']))
    ru=e['su'][:n]/o['su'][:n]; re=e['se'][:n]/o['se'][:n]
    d_between=2*np.log(ru); d_resid=-2*np.log(re); tot=d_between+d_resid
    frac=np.where(np.abs(tot)>1e-9, d_between/tot, np.nan)
    dec[mk]={'between_scale_ratio':summ(ru),'residual_scale_ratio':summ(re),
             'logit_change_total':summ(tot),'logit_change_from_between':summ(d_between),
             'logit_change_from_residual':summ(d_resid),
             'fraction_of_change_from_between_component':summ(frac[np.isfinite(frac)]),
             'prob_between_scale_increased':float((ru>1).mean())}
for mk in ['Testosterone','Cortisol']:
    o=runs['own_neuroendocrine']['_raw'][mk]; e=runs['external_neuroendocrine']['_raw'][mk]
    n=min(len(o['su']),len(e['su']))
    ru=e['su'][:n]/o['su'][:n]; re=e['se'][:n]/o['se'][:n]
    dec[mk]={'between_scale_ratio':summ(ru),'residual_scale_ratio':summ(re),
             'prob_between_scale_increased':float((ru>1).mean())}

for k in list(runs): runs[k].pop('_raw')
res={'phase':'8_corrected_uniform_estimator','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),
 'purpose':'Corrige quatro problemas levantados na revisao: estimador nao uniforme, ausencia de intervalos, ausencia de contrastes posteriores, e decomposicao sem incerteza. Acrescenta auditoria pre-declarada da coorte externa. Tudo ajustado em Stan; nenhum numero do amostrador proprio.',
 'estimator':'S computed on EVERY posterior draw as 100*sigma_u^2/(sigma_u^2+(sigma_e*sqrt(nu/(nu-2)))^2); posterior mean, median and 95% interval reported. Plug-in ratios of posterior means are NOT used anywhere.',
 'external_data_audit':{
   'criterion':'CK declining by more than 50% from post-match to 24 h, which contradicts established post-match CK kinetics (peak near 24 h, half-life about 1.5 days)',
   'criterion_declared_before_refitting':True,
   'athletes_excluded':implausible,
   'trajectories':{i:[float(ck.loc[i,'T1']),float(ck.loc[i,'T2']),float(ck.loc[i,'T3'])] for i in implausible},
   'note':'The same implausibility was documented in an earlier audit of this public dataset by the present authors and was not carried forward into the first version of this analysis.'},
 'cohorts':runs,'cross_cohort_contrasts':ctr,'within_cohort_marker_contrasts':within,
 'decomposition_with_uncertainty':dec,
 'elapsed_seconds':time.time()-t0}
json.dump(res,open('results_reanalysis/fase08_corrected.json','w'),indent=2)
print('\n=== CONTRASTES ENTRE COORTES (auditada) ===')
for mk in ['CK','LDH']:
    c=ctr[f'{mk}_own_vs_external_muscle_audited']
    print(f"  {mk:4s} diff={c['difference_pp']['mean']:+6.1f} pp [{c['difference_pp']['q025']:+.1f},{c['difference_pp']['q975']:+.1f}]  P(ext>own)={c['prob_external_exceeds_own']*100:.1f}%")
print('\n=== CK > LDH dentro de cada coorte ===')
for k,v in within.items(): print(f"  {k:26s} P={v['prob_CK_exceeds_LDH']*100:5.1f}%")
print('\n=== DECOMPOSICAO (auditada) ===')
for mk in ['CK','LDH']:
    d=dec[mk]
    print(f"  {mk:4s} razao entre={d['between_scale_ratio']['mean']:.2f} resid={d['residual_scale_ratio']['mean']:.2f}  "
          f"P(entre aumentou)={d['prob_between_scale_increased']*100:.0f}%")
print('CONCLUIDO',round(time.time()-t0,1),'s')
