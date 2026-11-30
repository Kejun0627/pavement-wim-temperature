"""Constrained multivariate forward-response model with Bayesian grid inversion.

Retrospective nested forward validation; no outer-score config selection or event removal.
Positive ramp coefficients ensure nondecreasing log response in log mass at fixed
context. A full Ledoit-Wolf residual covariance accounts for channel/feature error
dependence. Predictions minimize discrete-posterior MAPE, not squared log loss.
This is a statistical physical prior, not identified structural material physics.
"""
from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import json, time, hashlib
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib
from run_experiments import load_data, metrics, OUT, DEFAULT_DS
from wim_data import validate_protocol

RESPONSES=['imp_env','v_peak','P_west','p_group1_area','p_group2_area','p_mode1_band_rms','p_mode2_band_rms','p_mode3_band_rms']
CONTEXT=['speed_kmh','n_axle','w_evt_spatial_centroid','w_evt_spatial_width']+[f'w_evt_share{k}' for k in range(11,15)]
TEMPERATURE=['T_plate_mean','thermal_contrast']
FIXED={'n_intervals':6,'ridge':10.0,'grid_points':401,'prior_log_bandwidth':.25,'minimum_group_n':80,'covariance':'LedoitWolf complete-case residuals; global covariance fallback for insufficient complete cases','response_missing':'Nonpositive/unavailable responses are marginalized out of Gaussian likelihood, never treated as zeros','selected_on':'inner validation MAPE of temperature model only; matched no-temperature uses same selected uncertainty/prior settings'}

def ramps(z,knots):
    return np.minimum(np.maximum(np.asarray(z)[:,None]-knots[:-1],0),np.diff(knots))

def kde_logdensity(samples,grid,bandwidth):
    return logsumexp(-.5*((grid[:,None]-samples[None,:])/bandwidth)**2,axis=1)-np.log(len(samples)*bandwidth*np.sqrt(2*np.pi))

class ForwardInverse:
    def __init__(self,temperature=True):self.temperature=temperature
    def context(self,d):
        x=d[CONTEXT+(TEMPERATURE if self.temperature else [])].copy();x['speed_kmh']=np.log(x.speed_kmh)
        return x.replace([np.inf,-np.inf],np.nan)
    def response(self,d):
        a=d[RESPONSES].to_numpy(float);valid=np.isfinite(a)&(a>0);y=np.full_like(a,np.nan);y[valid]=np.log(a[valid]);return y,valid
    def fit(self,d):
        self.context_columns=list(self.context(d));self.imputer=SimpleImputer(strategy='median')
        c=self.imputer.fit_transform(self.context(d));self.scaler=StandardScaler().fit(c);c=self.scaler.transform(c)
        z=np.log(d.gross_weight_t.to_numpy(float));self.grid=np.linspace(z.min(),z.max(),FIXED['grid_points'])
        self.global_prior_samples=z.copy();self.group_prior_samples={g:z[d.route.to_numpy()==g] for g in [0,1,2]}
        self.models={};groups={'global':np.ones(len(d),bool)}
        for g in [0,1,2]:
            mask=d.route.to_numpy()==g
            if mask.sum()>=FIXED['minimum_group_n']:groups[g]=mask
        y,valid=self.response(d)
        for group,mask in groups.items():
            zg=z[mask];cg=c[mask];yg=y[mask];vg=valid[mask]
            knots=np.linspace(zg.min(),zg.max(),FIXED['n_intervals']+1)
            x=np.column_stack([np.ones(len(zg)),ramps(zg,knots),cg]);p=x.shape[1]
            penalty=np.sqrt(FIXED['ridge'])*np.eye(p);penalty[0,0]=0
            lower=np.full(p,-np.inf);lower[1:FIXED['n_intervals']+1]=0
            beta=[];fit_status=[]
            for j in range(y.shape[1]):
                ok=vg[:,j]
                if not ok.any():
                    raise ValueError(f'No positive training response: group={group}, response={RESPONSES[j]}')
                fit=lsq_linear(np.vstack([x[ok],penalty]),np.r_[yg[ok,j],np.zeros(p)],bounds=(lower,np.full(p,np.inf)),method='bvls',tol=1e-9,max_iter=300)
                if not fit.success:raise RuntimeError(f'Constrained forward fit failed: group={group}, response={j}: {fit.message}')
                beta.append(fit.x);fit_status.append(dict(success=bool(fit.success),cost=float(fit.cost),optimality=float(fit.optimality)))
            beta=np.column_stack(beta);res=yg-x@beta;complete=vg.all(axis=1)
            if complete.sum()>=20:
                covariance=LedoitWolf().fit(res[complete]).covariance_
                covariance_kind='full_shrunken_complete_case'
            elif group!='global':
                covariance=self.models['global']['covariance'].copy();covariance_kind='global_full_covariance_fallback'
            else:
                raise RuntimeError('Too few complete response cases for joint covariance')
            covariance += np.eye(len(RESPONSES))*1e-8
            self.models[group]=dict(knots=knots,beta=beta,covariance=covariance,n=int(mask.sum()),n_covariance=int(complete.sum()),covariance_kind=covariance_kind,fit_status=fit_status)
        return self
    def predict(self,d,sigma_scale=1.5,prior_global_mix=.05,return_posterior=False):
        c=self.scaler.transform(self.imputer.transform(self.context(d)));y,valid=self.response(d)
        masses=np.exp(self.grid);global_log=kde_logdensity(self.global_prior_samples,self.grid,FIXED['prior_log_bandwidth'])
        prior_by_group={}
        for g in np.unique(d.route.to_numpy()):
            sample=self.group_prior_samples[int(g)]
            group_log=kde_logdensity(sample,self.grid,FIXED['prior_log_bandwidth']) if len(sample)>=8 else global_log
            prior_by_group[int(g)]=np.logaddexp(np.log1p(-prior_global_mix)+group_log,np.log(prior_global_mix)+global_log)
        predictions=[];diagnostics=[];posteriors=[]
        for i,g in enumerate(d.route.to_numpy()):
            model=self.models.get(int(g),self.models['global']);beta=model['beta'];knots=model['knots']
            mean=beta[0]+ramps(self.grid,knots)@beta[1:FIXED['n_intervals']+1]+c[i]@beta[FIXED['n_intervals']+1:]
            prior=prior_by_group[int(g)]
            mask=valid[i]
            if mask.any():
                covariance=model['covariance'][np.ix_(mask,mask)]*sigma_scale**2
                delta=y[i,mask][None,:]-mean[:,mask]
                likelihood=-.5*np.einsum('ij,jk,ik->i',delta,np.linalg.inv(covariance),delta)
            else:likelihood=np.zeros(len(self.grid))
            logposterior=prior+likelihood;posterior=np.exp(logposterior-logsumexp(logposterior))
            # Grid is uniform in log mass: prior is a density in z=log W. No extra
            # 1/W Jacobian belongs in prior; 1/W below belongs to the MAPE loss.
            weights=posterior/masses;weights/=weights.sum();index=min(np.searchsorted(np.cumsum(weights),.5),len(masses)-1)
            predictions.append(masses[index]);diagnostics.append({'n_observed_responses':int(mask.sum()),'posterior_edge_mass':float(posterior[:3].sum()+posterior[-3:].sum()),'selected_grid_index':int(index)})
            if return_posterior:posteriors.append(posterior)
        return (np.asarray(predictions),diagnostics,np.asarray(posteriors)) if return_posterior else np.asarray(predictions)

def algebra_checks(model,examples):
    for fitted in model.models.values():
        values=ramps(model.grid,fitted['knots'])@fitted['beta'][1:FIXED['n_intervals']+1]
        assert np.diff(values,axis=0).min()>=-1e-9
        assert np.linalg.eigvalsh(fitted['covariance']).min()>0
    p,_,post=model.predict(examples,return_posterior=True);mass=np.exp(model.grid)
    for pred,prob in zip(p,post):
        risk=(np.abs(mass[:,None]-mass[None,:])/mass[None,:])@prob
        chosen=np.flatnonzero(np.isclose(mass,pred,rtol=1e-13,atol=0))[0]
        assert risk[chosen]<=risk.min()+1e-10
    return dict(monotone_forward_grid=True,positive_definite_covariances=True,posterior_MAPE_weighted_median_matches_exhaustive_grid=True,examples=len(examples))

def audit_saved(args):
    """Verify serialization and declared support without refitting or tuning."""
    result=args.output;protocol=json.loads(args.protocol.read_text(encoding='utf-8'))
    d=load_data(args.dataset,args.advanced,args.waveforms,args.baseline);validate_protocol(d,protocol);rows=[]
    for i,f in enumerate(protocol['outer_folds'],1):
        train=d[d.date<=f['train_end']];test=d[d.date.between(f['test_start'],f['test_end'])]
        saved=pd.read_csv(result/f'forward_fold{i}_predictions.csv');cfg=json.loads((result/f'forward_fold{i}_frozen.json').read_text())
        assert saved.ts.tolist()==test.ts.tolist()
        for name in ['forward_temperature','forward_no_temperature']:
            model=joblib.load(result/f'forward_fold{i}_{name}.joblib')
            pred=model.predict(test,**cfg);err=float(np.max(np.abs(pred-saved[name].to_numpy())))
            assert err<1e-10
            covariates=test.drop(columns=[c for c in test if c=='gross_weight_t' or c=='plate' or c.startswith('axle') and c.endswith('_t') or c in ['axle_sum_t','sum_minus_gross','band']])
            assert np.allclose(pred,model.predict(covariates,**cfg),rtol=0,atol=0)
            y,valid=model.response(train)
            for group,fit in model.models.items():
                mask=np.ones(len(train),bool) if group=='global' else train.route.to_numpy()==group
                assert valid[mask].sum(axis=0).min()>0
            diagnostics=pd.read_csv(result/f'forward_fold{i}_{name}_diagnostics.csv')
            rows.append(dict(fold=i,model=name,max_serialization_error=err,
                target_and_identifiers_unnecessary_for_inference=True,
                min_positive_train_responses=int(valid.sum(axis=0).min()),
                n_test_outside_train_mass_support=int(((test.gross_weight_t<np.exp(model.grid[0])-1e-12)|(test.gross_weight_t>np.exp(model.grid[-1])+1e-12)).sum()),
                fraction_missing_any_response=float((diagnostics.n_observed_responses<len(RESPONSES)).mean()),
                mean_posterior_boundary_probability=float(diagnostics.posterior_edge_mass.mean()),
                **algebra_checks(model,train.head(3))))
    (result/'forward_saved_audit.json').write_text(json.dumps({'status':'pass','rows':rows},indent=2),encoding='utf-8')
    print(json.dumps({'status':'pass','n_saved_models':len(rows)}),flush=True)

def main(args):
    result=args.output;result.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(args.protocol.read_text(encoding='utf-8'))
    declared=dict(FIXED,sigma_candidates=[1.0,1.5,2.0],prior_global_mix_candidates=[.05,.25],responses=RESPONSES,context=CONTEXT,temperature=TEMPERATURE,protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest())
    (result/'forward_protocol.json').write_text(json.dumps(declared,indent=2),encoding='utf-8')
    d=load_data(args.dataset,args.advanced,args.waveforms,args.baseline);validate_protocol(d,protocol);allmetrics=[];allpred=[];checks=[];start=time.time()
    for i,f in enumerate(protocol['outer_folds'],1):
        inner=d[d.date<=f['inner_train_end']];validation=d[d.date.between(f['inner_validation_start'],f['train_end'])]
        candidate=ForwardInverse(True).fit(inner);scores=[]
        for sigma in declared['sigma_candidates']:
            for mix in declared['prior_global_mix_candidates']:
                p=candidate.predict(validation,sigma,mix);scores.append(dict(sigma_scale=sigma,prior_global_mix=mix,**metrics(validation.gross_weight_t.to_numpy(float),p)))
        pd.DataFrame(scores).to_csv(result/f'forward_fold{i}_inner_scores.csv',index=False)
        selected=min(scores,key=lambda r:r['MAPE']);cfg={k:selected[k] for k in ['sigma_scale','prior_global_mix']}
        (result/f'forward_fold{i}_frozen.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        train=d[d.date<=f['train_end']];test=d[d.date.between(f['test_start'],f['test_end'])]
        predictions=test[['ts','date','gross_weight_t','axle_type','T_plate_mean']].copy()
        foldrows=[]
        for temperature in [True,False]:
            name='forward_temperature' if temperature else 'forward_no_temperature'
            model=ForwardInverse(temperature).fit(train);p,diagnostic,_=model.predict(test,return_posterior=True,**cfg)
            row=dict(fold=i,model=name,**metrics(test.gross_weight_t.to_numpy(float),p));foldrows.append(row);allmetrics.append(row);predictions[name]=p
            pd.DataFrame(diagnostic).assign(ts=test.ts.to_numpy()).to_csv(result/f'forward_fold{i}_{name}_diagnostics.csv',index=False)
            check=algebra_checks(model,train.head(3));checks.append(dict(fold=i,model=name,**check))
            joblib.dump(model,result/f'forward_fold{i}_{name}.joblib')
            print(f'FOLD{i} {name} MAPE={row["MAPE"]:.4f}% n={len(test)} elapsed={time.time()-start:.1f}s',flush=True)
        predictions.to_csv(result/f'forward_fold{i}_predictions.csv',index=False);pd.DataFrame(foldrows).to_csv(result/f'forward_fold{i}_metrics.csv',index=False);allpred.append(predictions)
    pd.DataFrame(allmetrics).to_csv(result/'forward_nested_metrics.csv',index=False);joined=pd.concat(allpred,ignore_index=True);joined.to_csv(result/'forward_pooled_predictions.csv',index=False)
    pooled=[dict(model=name,**metrics(joined.gross_weight_t.to_numpy(float),joined[name].to_numpy())) for name in ['forward_temperature','forward_no_temperature']]
    pd.DataFrame(pooled).to_csv(result/'forward_pooled_metrics.csv',index=False)
    (result/'forward_verification.json').write_text(json.dumps({'status':'pass','checks':checks,'elapsed_seconds':time.time()-start,'no_outer_score_config_selection':True,'study_design':protocol.get('design','See protocol'), 'limitations':'Monotone forward response and posterior-optimal readout are model properties, not accuracy or physical-parameter identification guarantees. Exclusion from each fitting partition does not imply that the method architecture was developed without prior inspection of the month.'},indent=2),encoding='utf-8')
    print(pd.DataFrame(pooled).to_string(index=False),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=DEFAULT_DS)
    parser.add_argument('--advanced',type=Path,default=OUT/'data'/'advanced_features.csv')
    parser.add_argument('--baseline',type=Path,help='Optional regenerated 14-feature CSV')
    parser.add_argument('--waveforms',type=Path,default=OUT/'data'/'waveform_features.csv')
    parser.add_argument('--protocol',type=Path,default=OUT/'protocol.json')
    parser.add_argument('--output',type=Path,default=OUT/'results')
    parser.add_argument('--audit-saved',action='store_true')
    arguments=parser.parse_args()
    audit_saved(arguments) if arguments.audit_saved else main(arguments)
