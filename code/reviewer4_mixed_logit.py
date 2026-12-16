#!/usr/bin/env python3
"""Marine Policy JMPO-D-26-00909 R2: repeated-choice mixed-logit sensitivity.

Use ONLY the full-profile-corrected analytical choice CSV, not a price-only
reconstruction. All exports are aggregate model results. Python >=3.9;
requires numpy, pandas, scipy. No network or proprietary software needed.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, check_grad
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc, norm

ATTR = ['SQ', 'price', 'ahi_high', 'ahi_med', 'ahi_cook', 'ono', 'local', 'fresh', 'sust']
K = len(ATTR)
FOCAL = ['local', 'sust', 'fresh']
MODELS = {'CL': [], 'MXL_SQ': ['SQ'], 'MXL_SQ_local': ['SQ','local'],
          'MXL_SQ_sust': ['SQ','sust'], 'MXL_SQ_fresh': ['SQ','fresh'],
          'MXL_full': ['SQ','local','sust','fresh']}
# Internal price coefficient is per $10. All exported coefficients are per $1.
SCALE = np.ones(K); SCALE[1] = 0.1
CL_WTP = np.array([10.15,10.82,6.02])
MXL_WTP = np.array([10.18,10.35,6.30])
FIDX = [ATTR.index(a) for a in FOCAL]


def read_data(path):
    d = pd.read_csv(path)
    required = ['resp_id','card','alt','chosen','price','SQ','local','fresh','sust']
    missing = set(required) - set(d.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    if d[required].isna().any().any(): raise ValueError('Missing required values')
    if d.duplicated(['resp_id','card','alt']).any(): raise ValueError('Duplicate alternative rows')
    for a in ['ahi_high','ahi_med','ahi_cook','ono']:
        if 'species' in d:
            v = d.species.eq(a).astype(int)
            if a in d and not np.array_equal(pd.to_numeric(d[a]),v):
                raise ValueError(f'Species coding mismatch: {a}')
            d[a] = v
        elif a not in d: raise ValueError(f'Missing species and {a}')
    for a in ['chosen']+ATTR:
        d[a] = pd.to_numeric(d[a],errors='raise')
        if not np.isfinite(d[a]).all(): raise ValueError(f'Nonfinite {a}')
        if a!='price' and not d[a].isin([0,1]).all(): raise ValueError(f'Nonbinary {a}')
    if 'species' in d and not d.loc[d.SQ==0,'species'].isin(['mahimahi','ahi_high','ahi_med','ahi_cook','ono']).all():
        raise ValueError('Unexpected species coding in product rows')
    if (d[['ahi_high','ahi_med','ahi_cook','ono']].sum(axis=1)>1).any():
        raise ValueError('Species dummy variables not mutually exclusive')
    g=d.groupby(['resp_id','card'],sort=False)
    if not (g.size()==3).all() or not (g.chosen.sum()==1).all() or not (g.SQ.sum()==1).all():
        raise ValueError('Every task must contain 3 alternatives, 1 chosen and 1 opt-out')
    if not (d.groupby('resp_id').card.nunique()==6).all(): raise ValueError('Expected six tasks per respondent')
    if d.resp_id.nunique()!=359 or len(g)!=2154 or len(d)!=6462:
        raise ValueError(f'Wrong analytical sample: {d.resp_id.nunique()} people, {len(g)} tasks, {len(d)} rows')
    if not (d.loc[d.SQ==1,ATTR[1:]]==0).all().all(): raise ValueError('Opt-out attributes must be zero')
    if not (d.loc[d.SQ==0,'price']>0).all(): raise ValueError('Nonpositive product price')
    if (d.assign(optchosen=d.SQ*d.chosen).groupby('resp_id').optchosen.sum()==6).any():
        raise ValueError('All-opt-out respondents should already have been excluded')
    d = d.sort_values(['resp_id','card','alt']).reset_index(drop=True)
    X=d[ATTR].to_numpy(float).reshape(359,6,3,K)
    X[...,1]/=10
    Y=d.chosen.to_numpy(float).reshape(359,6,3)
    return X,Y


def halton(draws, seed):
    if draws<2 or draws%2: raise ValueError('Use an even number of draws')
    # Fixed common random numbers across iterations, shared quadrature nodes
    # across people. Antithetic pairs and independent scrambled replications.
    u=qmc.Halton(d=4,scramble=True,seed=seed).random(draws//2)
    z=ndtri(np.clip(u,1e-12,1-1e-12))
    return np.vstack([z,-z])


class Likelihood:
    def __init__(self,X,Y,random,z,chunk=24):
        self.X=X; self.Y=Y; self.n=len(X); self.inds=[ATTR.index(a) for a in random]
        self.z=z[:,[['SQ','local','sust','fresh'].index(a) for a in random]] if random else np.zeros((1,0))
        self.R=len(self.z); self.chunk=chunk
        self.chosenX=np.einsum('ntj,ntjk->ntk',Y,X)
    def __call__(self,theta,individual=False):
        b=theta[:K]; sd=theta[K:]
        B=np.broadcast_to(b,(self.R,K)).copy()
        if len(sd): B[:,self.inds]+=self.z*sd
        nll=0.; grad=np.zeros_like(theta); people=[]
        for s in range(0,self.n,self.chunk):
            x=self.X[s:s+self.chunk]; cx=self.chosenX[s:s+self.chunk]
            # Draw-specific coefficients are constant across a person's six tasks.
            v=np.einsum('ntjk,rk->nrtj',x,B,optimize=True)
            den=logsumexp(v,axis=-1)
            chosen_v=np.einsum('ntk,rk->nrt',cx,B,optimize=True)
            # First multiply task probabilities (sum logs), THEN integrate draws.
            seq=(chosen_v-den).sum(axis=-1)
            lse=logsumexp(seq,axis=1)
            li=lse-np.log(self.R); nll-=li.sum()
            w=np.exp(seq-lse[:,None])
            p=np.exp(v-den[...,None])
            # Score for each person and draw, then posterior-weighted draw average.
            score=cx.sum(axis=1)[:,None,:]-np.einsum('nrtj,ntjk->nrk',p,x,optimize=True)
            gm=np.einsum('nr,nrk->nk',w,score,optimize=True)
            gs=np.einsum('nr,nra,ra->na',w,score[:,:,self.inds],self.z,optimize=True) if len(sd) else np.empty((len(x),0))
            gr=np.concatenate([gm,gs],axis=1)
            grad-=gr.sum(axis=0)
            if individual: people.append(gr)
        if individual: return nll,grad,np.concatenate(people)
        return nll,grad


def fit(lik,starts,label,draws,seed,log):
    bounds=[(None,None)]*K + [(0.,None)]*len(lik.inds)
    bounds[1]=(None,-1e-5)
    candidates=[]
    for i,start in enumerate(starts):
        r=minimize(lik,np.asarray(start),jac=True,method='L-BFGS-B',bounds=bounds,
                   options={'maxiter':650,'ftol':1e-12,'gtol':1e-5,'maxls':40})
        # At SD=0, only a gradient toward a positive SD is a violation.
        pg=r.jac.copy()
        for j in range(K,len(pg)):
            if r.x[j]<=1e-7 and pg[j]>0: pg[j]=0
        if r.x[1]>=-1.01e-5 and pg[1]<0: pg[1]=0
        gmax=float(np.max(np.abs(pg)))
        ok=bool(r.success and gmax<0.01 and r.x[1]<-1.01e-5 and np.isfinite(r.fun))
        rec=dict(model=label,draws=draws,seed=seed,start=i,loglik=-float(r.fun),
                 optimizer_success=bool(r.success),gradient_max=gmax,acceptable=ok,
                 iterations=int(r.nit),message=str(r.message))
        log.append(rec); print(json.dumps(rec),flush=True)
        if np.isfinite(r.fun): candidates.append((r,ok,gmax))
    if not candidates: raise RuntimeError(f'No finite fit for {label}')
    # Never silently prefer an inferior "successful" fit over a higher likelihood.
    r,ok,pg=min(candidates,key=lambda x:x[0].fun)
    return dict(theta=r.x,nll=float(r.fun),ok=ok,grad=pg,draws=draws,seed=seed,lik=lik)


def wtp(theta):
    return -theta[FIDX]/(theta[1]*SCALE[1])


def baseline_check(fit_,kind):
    ref_ll,ref_wtp=(-2066.4,CL_WTP) if kind=='CL' else (-1915.5,MXL_WTP)
    ll=-fit_['nll']; est=wtp(fit_['theta'])
    # Simulation nodes differ from the original for MXL; allow a small tolerance.
    ll_tol,wtp_tol=(0.25,0.04) if kind=='CL' else (0.75,0.12)
    ok=fit_['ok'] and abs(ll-ref_ll)<=ll_tol and np.max(abs(est-ref_wtp))<=wtp_tol
    # Extra safeguard against the old price-only coding, using all reported WTPs.
    expected=np.array([12.59,6.31,3.71,-2.37]) if kind=='CL' else np.array([12.74,6.98,3.16,-2.53])
    actual=-fit_['theta'][2:6]/(fit_['theta'][1]*SCALE[1])
    ok=bool(ok and np.max(abs(actual-expected))<=wtp_tol)
    print(f'{kind} checkpoint: LL={ll:.4f}, focal WTP={est}, species WTP={actual}, PASS={ok}',flush=True)
    return ok


def covariance(f):
    """Observed Hessian and respondent-cluster sandwich; no Wald inference at a boundary."""
    t=f['theta']; lik=f['lik']; p=len(t)
    if not f['ok']: return None,None,{'hessian_status':'fit_not_acceptable'}
    if np.any(t[K:]<1e-4): return None,None,{'hessian_status':'SD_at_or_near_boundary; Wald inference suppressed'}
    H=np.zeros((p,p))
    for j in range(p):
        h=1e-4*max(1.,abs(t[j])); e=np.zeros(p); e[j]=h
        H[:,j]=(lik(t+e)[1]-lik(t-e)[1])/(2*h)
    H=(H+H.T)/2; eig=np.linalg.eigvalsh(H)
    cond=float(np.linalg.cond(H))
    diag={'hessian_min_eigenvalue':float(eig.min()),'hessian_condition':cond}
    if eig.min()<=0 or cond>1e10:
        return None,None,{**diag,'hessian_status':'nonpositive_or_ill_conditioned; inference suppressed'}
    C=np.linalg.inv(H)
    _,_,s=lik(t,individual=True)
    robust=C@(s.T@s)@C*len(s)/(len(s)-1)
    if (np.diag(C)<=0).any() or (np.diag(robust)<=0).any():
        return None,None,{**diag,'hessian_status':'invalid_covariance; inference suppressed'}
    return C,robust,{**diag,'hessian_status':'OK'}


def se_delta(grad,C):
    return float(np.sqrt(max(0.,grad@C@grad))) if C is not None else np.nan


def summarize(label,f,random,C,rob,diag):
    t=f['theta']; ll=-f['nll']; p=len(t); denom=-t[1]*SCALE[1]
    row=dict(model=label,respondents=359,choice_tasks=2154,parameters=p,loglik=ll,
             AIC=2*p-2*ll,BIC_respondent=p*np.log(359)-2*ll,
             BIC_choice_task=p*np.log(2154)-2*ll,draws=f['draws'],seed=f['seed'],
             acceptable=f['ok'],gradient_max=f['grad'],**diag)
    co=[]; out=[]
    for j,a in enumerate(ATTR+['SD_'+a for a in random]):
        factor=SCALE[j] if j<K else 1.
        grad=np.zeros(p); grad[j]=factor
        co.append(dict(model=label,parameter=a,estimate=t[j]*factor,
                       se_hessian=se_delta(grad,C),se_respondent_robust=se_delta(grad,rob)))
    for a in ATTR[2:]:
        j=ATTR.index(a); mu=t[j]/denom
        grad=np.zeros(p); grad[j]=1/denom; grad[1]=t[j]*SCALE[1]/denom**2
        sem=se_delta(grad,rob); se_h=se_delta(grad,C)
        sd=0.; sdse=np.nan; sdse_h=np.nan
        if a in random:
            k=K+random.index(a); sd=t[k]/denom
            gs=np.zeros(p); gs[k]=1/denom; gs[1]=t[k]*SCALE[1]/denom**2
            sdse=se_delta(gs,rob); sdse_h=se_delta(gs,C)
        out.append(dict(model=label,attribute=a,random=a in random,mean_wtp=mu,
                        mean_se_hessian=se_h,mean_se_robust=sem,
                        mean_ci_low=mu-1.96*sem,mean_ci_high=mu+1.96*sem,
                        distribution_sd=sd,distribution_sd_se_hessian=sdse_h,
                        distribution_sd_se_robust=sdse,
                        distribution_p05=mu+norm.ppf(.05)*sd,
                        distribution_p50=mu,distribution_p95=mu+norm.ppf(.95)*sd,
                        distribution_fraction_positive=norm.cdf(mu/sd) if sd>1e-12 else float(mu>0)))
    return row,co,out


def self_test():
    rng=np.random.default_rng(20)
    X=rng.normal(size=(5,6,3,K)); Y=np.eye(3)[rng.integers(0,3,size=(5,6))]
    t=np.r_[rng.normal(0,.3,K),[.8,.5,.3,.2]]
    z=halton(32,12); L=Likelihood(X,Y,MODELS['MXL_full'],z,chunk=2)
    err=check_grad(lambda a:L(a)[0],lambda a:L(a)[1],t)
    if err>1e-4: raise AssertionError(f'Gradient check failed: {err}')
    # Independent direct enumeration of sequence probabilities.
    direct=0.
    for i in range(len(X)):
        probs=[]
        for node in z:
            b=t[:K].copy(); b[L.inds]+=t[K:]*node
            v=X[i]@b; p=np.exp(v-logsumexp(v,axis=1,keepdims=True))
            probs.append(np.prod(np.sum(p*Y[i],axis=1)))
        direct-=np.log(np.mean(probs))
    np.testing.assert_allclose(L(t)[0],direct,atol=1e-10)
    base=Likelihood(X,Y,[],z); np.testing.assert_allclose(base(t[:K])[0],L(np.r_[t[:K],np.zeros(4)])[0],atol=1e-10)
    print(f'Self-test passed: gradient error {err:.3g}; direct sequence likelihood and CL nesting verified.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--choices',type=Path)
    ap.add_argument('--out',type=Path,default=Path('outputs/reviewer4_mxl'))
    ap.add_argument('--screen-draws',type=int,default=256)
    ap.add_argument('--draws',type=int,default=1024)
    ap.add_argument('--check-draws',type=int,default=2048)
    ap.add_argument('--seed',type=int,default=426)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--baseline-only',action='store_true')
    args=ap.parse_args()
    if args.self_test: self_test(); return
    if args.choices is None: ap.error('--choices is required (or use --self-test)')
    for n in [args.screen_draws,args.draws,args.check_draws]:
        if n<2 or n%2: ap.error('draw counts must be positive even numbers')
    if not args.screen_draws<=args.draws<=args.check_draws: ap.error('require screen <= final <= check draws')
    X,Y=read_data(args.choices); args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()): raise ValueError('Output directory must be empty; use a new --out path to prevent mixing results')
    log=[]; models=[]; coeff=[]; wrows=[]; checks=[]
    def save():
        for name,rows in [('optimization_log',log),('model_comparison',models),('coefficients',coeff),('wtp_distributions',wrows),('draw_stability',checks)]:
            pd.DataFrame(rows).to_csv(args.out/(name+'.csv'),index=False)
    def record(label,f,ran):
        C,rob,diag=covariance(f)
        row,co,wr=summarize(label,f,ran,C,rob,diag)
        models.append(row); coeff.extend(co); wrows.extend(wr); save()
    meta=dict(input_sha256=hashlib.sha256(args.choices.read_bytes()).hexdigest(),
              N=359,T=6,J=3,screen_draws=args.screen_draws,draws=args.draws,check_draws=args.check_draws,seed=args.seed,
              numpy=np.__version__,pandas=pd.__version__,scipy=__import__('scipy').__version__,
              random_distribution='independent normal; price fixed negative; Mahimahi reference',
              note='Distribution percentiles are not confidence intervals. Variance boundary tests are nonstandard; no ordinary chi-square LRT reported.')
    (args.out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    z=halton(args.draws,args.seed); zs=halton(args.screen_draws,args.seed); zc=halton(args.check_draws,args.seed+1)
    # Reproduce conditional logit before spending time on simulated likelihood.
    start=np.zeros(K); start[1]=-.7
    cl=fit(Likelihood(X,Y,[],z),[start],'CL',1,args.seed,log)
    record('CL',cl,[])
    if not baseline_check(cl,'CL'): sys.exit('STOP: corrected CL baseline not reproduced. Check CSV provenance/coding. No extended estimates.')
    sq=fit(Likelihood(X,Y,['SQ'],z),[np.r_[cl['theta'],.7],np.r_[cl['theta'],1.8]],'MXL_SQ',args.draws,args.seed,log)
    record('MXL_SQ',sq,['SQ'])
    if not baseline_check(sq,'MXL_SQ'): sys.exit('STOP: submitted MXL baseline not reproduced. Check data or simulation draws.')
    if args.baseline_only: return
    # Incremental specifications help diagnose whether a single random attribute
    # drives the result and provide informed starts for the four-random model.
    singles={}
    for a in FOCAL:
        ran=['SQ',a]; label='MXL_SQ_'+a
        f=fit(Likelihood(X,Y,ran,zs),[np.r_[sq['theta'],.35],np.r_[sq['theta'],1.0]],label+'_screen',args.screen_draws,args.seed,log)
        singles[a]=f
        final=fit(Likelihood(X,Y,ran,z),[f['theta'],np.r_[sq['theta'],.7]],label,args.draws,args.seed,log)
        record(label,final,ran); singles[a]=final
    ran=MODELS['MXL_full']; init=np.r_[sq['theta'],[max(.15,singles[a]['theta'][-1]) for a in FOCAL]]
    rng=np.random.default_rng(args.seed)
    alt=init.copy(); alt[K+1:]=.25
    alt2=init.copy(); alt2[:K]+=rng.normal(0,.08,K); alt2[1]=min(alt2[1],-.1); alt2[K+1:]=.9
    screen=fit(Likelihood(X,Y,ran,zs),[init,alt,alt2],'MXL_full_screen',args.screen_draws,args.seed,log)
    final=fit(Likelihood(X,Y,ran,z),[screen['theta'],init,alt2],'MXL_full',args.draws,args.seed,log)
    record('MXL_full',final,ran)
    # Higher draw count AND independent scramble; compare re-estimated parameters.
    check=fit(Likelihood(X,Y,ran,zc),[final['theta'],init],'MXL_full_check',args.check_draws,args.seed+1,log)
    record('MXL_full_check',check,ran)
    for a in FOCAL:
        i=ATTR.index(a); j=K+ran.index(a)
        u,v=final['theta'],check['theta']
        m1=-u[i]/(u[1]*SCALE[1]); m2=-v[i]/(v[1]*SCALE[1]); s1=-u[j]/(u[1]*SCALE[1]); s2=-v[j]/(v[1]*SCALE[1])
        checks.append(dict(attribute=a,mean_primary=m1,mean_check=m2,mean_difference=m2-m1,
                           sd_primary=s1,sd_check=s2,sd_difference=s2-s1))
    save()
    print('Completed. Review optimization_log, Hessian status, nested-model fit, and draw_stability before interpreting.',flush=True)
    if not(final['ok'] and check['ok']): print('WARNING: extended-model convergence unresolved; do not report as final.',flush=True)
    if any(abs(r['mean_difference'])>.25 or abs(r['sd_difference'])>.5 for r in checks):
        print('WARNING: sensitivity to simulation draws; increase draws and assess stability.',flush=True)

if __name__=='__main__': main()
