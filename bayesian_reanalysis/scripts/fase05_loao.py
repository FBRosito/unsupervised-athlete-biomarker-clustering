import json, time, hashlib
from datetime import datetime
import numpy as np, pandas as pd, arviz as az
from cmdstanpy import CmdStanModel
N,T=18,3
DATA='/Users/fernando.rosito/workspace/arquivos_extras_locais/dados_base.csv'
cols=['CPK pré (u/L)','CPK pós (u/L)','CPK 24h (u/L)','LDH pre (u/L)','LDH pós (u/L)','LDH 24h (u/L)']
df=pd.read_csv(DATA,usecols=cols); o=df.loc[df.notna().all(axis=1)].to_numpy(float)
y=np.empty((N,T,2)); y[:,:,0]=o[:,:3]; y[:,:,1]=o[:,3:]; y=np.log(y)
h=hashlib.sha256(open(DATA,'rb').read()).hexdigest()
m=CmdStanModel(stan_file='stan/muscle_panel.stan')
F=np.sqrt(5/3)
def run(yy,seed,warm=1500,samp=1500,chains=4):
    f=m.sample(data=dict(N=len(yy),T=T,y=yy.tolist(),nu=5.0,prior_mu_mean=5.5,prior_mu_sd=1.0,
        prior_scale_sd=0.5,lkj_eta=1.0),chains=chains,parallel_chains=chains,
        iter_warmup=warm,iter_sampling=samp,seed=seed,show_progress=False)
    d=f.draws_pd()
    g=lambda k: d[k].to_numpy()
    su=[g('scale_u[1]'),g('scale_u[2]')]; se=[g('scale_e[1]'),g('scale_e[2]')]
    share=[100*su[k]**2/(su[k]**2+(se[k]*F)**2) for k in (0,1)]
    return dict(div=int(f.method_variables()['divergent__'].sum()),
        rhat=float(max(az.rhat(v.reshape(chains,samp)) for v in su+se)),
        ck_share=float(share[0].mean()), ldh_share=float(share[1].mean()),
        scale_random_CK=float(su[0].mean()), scale_random_LDH=float(su[1].mean()))
t0=time.time()
full=run(y,777,2000,2000,8)
print('completo: CK%',round(full['ck_share'],1),'LDH%',round(full['ldh_share'],1),flush=True)
loao=[]
for i in range(N):
    r=run(np.delete(y,i,axis=0),9000+i); loao.append(r)
    print(f'LOAO sem atleta {i+1:2d}: CK%={r["ck_share"]:.1f} LDH%={r["ldh_share"]:.1f} div={r["div"]} t={time.time()-t0:.0f}s',flush=True)
ck=np.array([r['ck_share'] for r in loao]); ld=np.array([r['ldh_share'] for r in loao])
print('LOAO concluido. Iniciando bootstrap por atleta...',flush=True)
rng=np.random.default_rng(4242); B=150; bck=[];bld=[];bdiv=0
for b in range(B):
    idx=rng.integers(0,N,N); r=run(y[idx],50000+b,1000,1000,4)
    bck.append(r['ck_share']); bld.append(r['ldh_share']); bdiv+=r['div']
    if (b+1)%25==0: print(f'  bootstrap {b+1}/{B} t={time.time()-t0:.0f}s',flush=True)
bck=np.array(bck); bld=np.array(bld)
res={'phase':'5_stability_loao_bootstrap','status':'complete',
 'created_at':datetime.now().astimezone().isoformat(),'data_source_sha256':h,
 'engine':{'backend':'CmdStan 2.40.0 via cmdstanpy','algorithm':'NUTS'},
 'quantity':'between-athlete share of total variance (%), computed from posterior mean components; residual on the implied-SD scale (nu=5)',
 'full_cohort':{'ck_between_share_pct':full['ck_share'],'ldh_between_share_pct':full['ldh_share'],
   'divergences':full['div'],'max_rhat_scales':full['rhat']},
 'leave_one_athlete_out':{'n_refits':N,'chains':4,'draws':6000,
   'ck_between_share_pct':{'min':float(ck.min()),'median':float(np.median(ck)),'max':float(ck.max()),'range':float(ck.max()-ck.min())},
   'ldh_between_share_pct':{'min':float(ld.min()),'median':float(np.median(ld)),'max':float(ld.max()),'range':float(ld.max()-ld.min())},
   'ck_exceeds_ldh_in_all_refits':bool((ck>ld).all()),
   'total_divergences':int(sum(r['div'] for r in loao)),
   'max_rhat_across_refits':float(max(r['rhat'] for r in loao)),
   'no_athlete_identifiers_saved':True},
 'athlete_level_bootstrap':{'replicates':B,'chains':4,'draws':4000,
   'ck_between_share_pct':{'mean':float(bck.mean()),'q025':float(np.quantile(bck,.025)),'q975':float(np.quantile(bck,.975))},
   'ldh_between_share_pct':{'mean':float(bld.mean()),'q025':float(np.quantile(bld,.025)),'q975':float(np.quantile(bld,.975))},
   'ck_exceeds_ldh_in_pct_of_replicates':float(100*(bck>bld).mean()),
   'total_divergences':int(bdiv)},
 'notes':['Resampling is at the athlete level, never at the observation level.',
   'Shorter chains than the primary fit; used for stability, not for reported posteriors.',
   'No athlete identifiers, measurements or individual scores saved.'],
 'elapsed_seconds':time.time()-t0}
json.dump(res,open('results_reanalysis/fase05_stability.json','w'),indent=2)
print('CONCLUIDO',round(time.time()-t0,1),'s')
