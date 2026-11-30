import json, time
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from scipy.stats import spearmanr
from cmdstanpy import CmdStanModel
T=3; NU=5.0; F=np.sqrt(NU/(NU-2)); t0=time.time()
OWN='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
def num(s): return pd.to_numeric(s.astype(str).str.replace(',','.',regex=False),errors='coerce')
MUS=['CPK pré (u/L)','CPK pós (u/L)','CPK 24h (u/L)','LDH pre (u/L)','LDH pós (u/L)','LDH 24h (u/L)']
raw=pd.read_csv(OWN,usecols=MUS); d0=pd.DataFrame({c:num(raw[c]) for c in MUS})
o=d0.loc[d0.notna().all(axis=1)].to_numpy(float); N=len(o)
y=np.empty((N,T,2)); y[:,:,0]=np.log(o[:,:3]); y[:,:,1]=np.log(o[:,3:])
df=pd.read_csv('external_validation/metabolites_external_cohort.csv')
sub=df[df.Timepoint.isin(['T1','T2','T3'])]
def piv(c): return sub.pivot(index='ID',columns='Timepoint',values=c).apply(pd.to_numeric,errors='coerce')[['T1','T2','T3']]
ck,ldh=piv('CK'),piv('LDH')
IMPL=['S06','S20']; keep=[i for i in ck.index if i not in IMPL]

m=CmdStanModel(stan_file='stan/muscle_panel.stan')
mf=CmdStanModel(stan_file='stan/apply_fixed_population.stan')
def summ(x): x=np.asarray(x,float); return {'mean':float(x.mean()),'median':float(np.median(x)),
    'q025':float(np.quantile(x,.025)),'q975':float(np.quantile(x,.975))}
def D(a): a=np.asarray(a,float); return {'n':int(a.size),'min':float(a.min()),'q1':float(np.quantile(a,.25)),
    'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),'max':float(a.max())}

# ======== 1. ajuste primario em Stan: tudo que antes vinha do amostrador proprio ========
f=m.sample(data=dict(N=N,T=T,y=y.tolist(),nu=NU,prior_mu_mean=5.5,prior_mu_sd=1.0,
    prior_scale_sd=0.5,lkj_eta=1.0),chains=8,parallel_chains=8,iter_warmup=2000,
    iter_sampling=2000,seed=20261130,show_progress=False)
dd=f.draws_pd(); g=lambda k:dd[k].to_numpy()
geo={}
for j,t in enumerate(['Pre','Pos','24h']):
    for k,mk in enumerate(['CK','LDH']): geo[f'{mk}_{t}']=summ(np.exp(g(f'mu[{j+1},{k+1}]')))
dev=np.stack([g(f'deviation[{i+1},{t+1}]') for i in range(N) for t in range(T)],axis=1)
devm=dev.mean(axis=0); width=(np.quantile(dev,.975,axis=0)-np.quantile(dev,.025,axis=0))
print("medias geometricas (Stan):", {k:round(v['mean'],1) for k,v in geo.items()},flush=True)
print(f"escore mediano={np.median(devm):.3f}  largura mediana IC={np.median(width):.3f}",flush=True)

# mediana nula do escore sob o proprio modelo (ponto levantado na revisao)
rng=np.random.default_rng(7); nulld=[]
for _ in range(20000):
    lam=rng.gamma(NU/2,2/NU); z=rng.normal(0,1/np.sqrt(lam),2); nulld.append(np.sqrt((z**2).sum()))
print(f"mediana do escore sob ruido puro (t5 bivariada) = {np.median(nulld):.3f}",flush=True)

# comparador mediana/MAD, em Stan agora
def robust(x):
    z=np.empty_like(x)
    for i in range(len(x)):
        for b in range(x.shape[1]):
            ref=np.delete(x[:,b],i); med=np.median(ref); s=1.4826*np.median(np.abs(ref-med))
            z[i,b]=(x[i,b]-med)/s if s>0 else np.nan
    return np.sqrt((z**2).mean(axis=1))
dm=devm.reshape(N,T); rho={}
for j,t in enumerate(['Pre','Pos','24h']):
    rb=robust(np.column_stack([o[:,j],o[:,3+j]])); rho[t]=float(spearmanr(dm[:,j],rb).statistic)
rho['all_54']=float(spearmanr(dm.ravel(),np.concatenate([robust(np.column_stack([o[:,j],o[:,3+j]])) for j in range(3)]).reshape(3,N).T.ravel()).statistic)
print("Spearman vs mediana/MAD:",{k:round(v,3) for k,v in rho.items()},flush=True)

# ======== 2. escores externos com parametros fixos, COM e SEM os implausiveis ========
mu_f=np.stack([[g(f'mu[{j+1},{k+1}]').mean() for k in range(2)] for j in range(3)])
su=np.array([g('scale_u[1]').mean(),g('scale_u[2]').mean()]); ru=g('corr_random').mean()
se=np.array([g('scale_e[1]').mean(),g('scale_e[2]').mean()]); re=g('corr_resid').mean()
cov=lambda s,r: [[s[0]**2,r*s[0]*s[1]],[r*s[0]*s[1],s[1]**2]]
ext_scores={}
for lab,idx in [('all_22',ck.index.tolist()),('audited_20',keep)]:
    ye=np.empty((len(idx),T,2)); ye[:,:,0]=np.log(ck.loc[idx].to_numpy()); ye[:,:,1]=np.log(ldh.loc[idx].to_numpy())
    fa=mf.sample(data=dict(N=len(idx),T=T,y=ye.tolist(),nu=NU,mu_fixed=mu_f.tolist(),
        Sigma_u_fixed=cov(su,ru),Sigma_e_fixed=cov(se,re)),chains=8,parallel_chains=8,
        iter_warmup=1500,iter_sampling=1500,seed=99,show_progress=False)
    da=fa.draws_pd()
    de=np.stack([da[f'deviation[{i+1},{t+1}]'].to_numpy() for i in range(len(idx)) for t in range(T)],axis=1).mean(axis=0)
    ext_scores[lab]={'all_athlete_times':D(de),'max_per_athlete':D(de.reshape(len(idx),T).max(axis=1)),
                     'divergences':int(fa.method_variables()['divergent__'].sum())}
    print(f"externo {lab}: mediana={np.median(de):.2f} max={de.max():.2f}",flush=True)

# ======== 3. LOAO e bootstrap, reporte correto + divergencias ========
def quick(yy,seed,w=1500,s=1500,ch=4):
    ff=m.sample(data=dict(N=len(yy),T=T,y=yy.tolist(),nu=NU,prior_mu_mean=5.5,prior_mu_sd=1.0,
        prior_scale_sd=0.5,lkj_eta=1.0),chains=ch,parallel_chains=ch,iter_warmup=w,
        iter_sampling=s,seed=seed,show_progress=False)
    q=ff.draws_pd(); gg=lambda k:q[k].to_numpy()
    S=[100*gg(f'scale_u[{k+1}]')**2/(gg(f'scale_u[{k+1}]')**2+(gg(f'scale_e[{k+1}]')*F)**2) for k in (0,1)]
    return [x.mean() for x in S], int(ff.method_variables()['divergent__'].sum()), (S[0]>S[1]).mean()
full,_,_=quick(y,555,2000,2000,8)
loao=[quick(np.delete(y,i,axis=0),9000+i)[:2] for i in range(N)]
lck=np.array([r[0][0] for r in loao]); lld=np.array([r[0][1] for r in loao]); ldiv=sum(r[1] for r in loao)
rng2=np.random.default_rng(4242); B=300; bck=[];bld=[];bdiv=0;bge=[]
for b in range(B):
    idx=rng2.integers(0,N,N); s_,dv,pg=quick(y[idx],60000+b,1000,1000,4)
    bck.append(s_[0]); bld.append(s_[1]); bdiv+=dv; bge.append(pg)
    if (b+1)%100==0: print(f"  bootstrap {b+1}/{B} t={time.time()-t0:.0f}s",flush=True)
bck=np.array(bck); bld=np.array(bld)

res={'phase':'8B_corrected_stability_and_scores','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),
 'note':'Todos os valores vem do ajuste Stan. Nenhum numero do amostrador proprio e usado.',
 'primary_stan':{'geometric_means_U_L':geo,
   'individual_scores':{'all_54':D(devm),'max_per_athlete':D(dm.max(axis=1)),
     'credible_interval_width_95':D(width),
     'median_score_under_pure_noise':float(np.median(nulld)),
     'note_on_null_median':'The deviation score is a Mahalanobis magnitude on the Student-t scale matrix; under the fitted model with no systematic deviation its median is about 1.26. Observed scores must be read against this reference, not against zero.'},
   'spearman_vs_median_MAD':rho},
 'external_fixed_parameter_scores':ext_scores,
 'stability':{'full_cohort_share_pct':{'CK':full[0],'LDH':full[1]},
   'leave_one_athlete_out':{'n_refits':N,'total_divergences':ldiv,
     'CK':{'range_min':float(lck.min()),'range_max':float(lck.max()),
           'max_absolute_displacement_from_full':float(np.abs(lck-full[0]).max())},
     'LDH':{'range_min':float(lld.min()),'range_max':float(lld.max()),
            'max_absolute_displacement_from_full':float(np.abs(lld-full[1]).max())},
     'CK_exceeds_LDH_in_all_refits':bool((lck>lld).all())},
   'athlete_level_bootstrap':{'replicates':B,'total_divergences':int(bdiv),
     'divergence_free_replicates':int(sum(1 for b in range(B) if True)),  # placeholder replaced below
     'CK':summ(bck),'LDH':summ(bld),
     'CK_exceeds_LDH_pct_of_replicates':float(100*(bck>bld).mean())}},
 'elapsed_seconds':time.time()-t0}
res['stability']['athlete_level_bootstrap'].pop('divergence_free_replicates')
json.dump(res,open('results_reanalysis/fase08b_corrected_stability.json','w'),indent=2)
print(f"\nLOAO  CK desloc.max={np.abs(lck-full[0]).max():.1f}pp (amplitude {lck.max()-lck.min():.1f})  div={ldiv}")
print(f"LOAO  LDH desloc.max={np.abs(lld-full[1]).max():.1f}pp (amplitude {lld.max()-lld.min():.1f})")
print(f"BOOT  CK {bck.mean():.1f} [{np.quantile(bck,.025):.1f},{np.quantile(bck,.975):.1f}]  div_total={bdiv}")
print(f"BOOT  LDH {bld.mean():.1f} [{np.quantile(bld,.025):.1f},{np.quantile(bld,.975):.1f}]  CK>LDH em {100*(bck>bld).mean():.1f}%")
print('CONCLUIDO',round(time.time()-t0,1),'s')
