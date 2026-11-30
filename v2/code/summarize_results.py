"""Aggregate complete predeclared families; never select using outer outcomes.

Paired bootstrap resamples days within each outer fold, preserving the exact
paired events/models and the number of sampled days per fold. Its interval is
conditional on the fitted models; with a small number of days it is not a guarantee of
future performance, and it does not model dependence between consecutive days.
"""
from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,hashlib,json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiments import load_data,metrics,OUT,Estimator,DEFAULT_DS
from wim_data import validate_protocol

RESULTS_DIR=OUT/'results'
AUDIT_DIR=OUT/'audit'
PFN_SETTINGS=['none','temperature','calibrated05','physics_none','physics_temperature']

FAMILIES={
    'main':{'dir':'','prefix':'','models':['base','advanced','thermal','thermal_no_correction','thermal_no_temperature']},
    'forward':{'dir':'','prefix':'forward_','models':['forward_temperature','forward_no_temperature']},
    'tabpfn':{'dir':'tabpfn','prefix':'','models':[f'tabpfn_{setting}_{decision}' for setting in PFN_SETTINGS for decision in ['median','mape_grid']]},
}
PAIRS=[('thermal','thermal_no_correction','Main: thermal correction added, raw temperature retained'),
       ('thermal_no_correction','thermal_no_temperature','Main: raw temperature added, correction absent'),
       ('thermal','thermal_no_temperature','Main: temperature and correction jointly added'),
       ('forward_temperature','forward_no_temperature','Forward inverse: temperature added'),
       ('tabpfn_temperature_median','tabpfn_none_median','TabPFN median: temperature added'),
       ('tabpfn_temperature_mape_grid','tabpfn_none_mape_grid','TabPFN grid: temperature added'),
       ('tabpfn_calibrated05_median','tabpfn_temperature_median','TabPFN median: thermal correction added'),
       ('tabpfn_calibrated05_mape_grid','tabpfn_temperature_mape_grid','TabPFN grid: thermal correction added'),
       ('tabpfn_physics_temperature_median','tabpfn_physics_none_median','TabPFN physics median: temperature added'),
       ('tabpfn_physics_temperature_mape_grid','tabpfn_physics_none_mape_grid','TabPFN physics grid: temperature added')]
META=['ts','date','gross_weight_t','axle_type','T_plate_mean','fold']
DISPLAY={
    'base':'Compact + T','advanced':'Expanded + T','thermal':'Thermal correction + T',
    'thermal_no_correction':'Matched: correction off','thermal_no_temperature':'Matched: T off',
    'forward_temperature':'Monotone inverse + T','forward_no_temperature':'Monotone inverse: T off',
}
for setting,label in [('none','PFN compact: T off'),('temperature','PFN compact + T'),('calibrated05','PFN calibrated + T'),('physics_none','PFN physics: T off'),('physics_temperature','PFN physics + T')]:
    for decision,short in [('median','median'),('mape_grid','MAPE grid')]:DISPLAY[f'tabpfn_{setting}_{decision}']=label+' / '+short

def fold_folder(family,fold):
    folder=RESULTS_DIR/FAMILIES[family]['dir']
    if family=='tabpfn':
        candidates=[folder,folder/f'fold{fold}_run'];existing=[]
        for candidate in candidates:
            path=candidate/f'fold{fold}_predictions.csv'
            if path.exists():
                existing.append(candidate)
                if set(FAMILIES[family]['models']).issubset(pd.read_csv(path,nrows=0).columns):return candidate
        folder=existing[0] if existing else candidates[0]
    return folder

def read_complete(family,settings,protocol,expected):
    frames=[];inputs=[];expected_count=0
    for fold,split in enumerate(protocol['outer_folds'],1):
        folder=fold_folder(family,fold);path=folder/f'{settings["prefix"]}fold{fold}_predictions.csv'
        if not path.exists():return None,{'family':family,'status':'pending','reason':str(path)+' absent'}
        df=pd.read_csv(path)
        if not set(settings['models']).issubset(df.columns):
            return None,{'family':family,'status':'pending','reason':str(path)+' incomplete columns'}
        te=expected[expected.date.between(split['test_start'],split['test_end'])]
        expected_count+=len(te)
        assert df.ts.is_unique and set(df.ts)==set(te.ts),(family,fold,'event set mismatch')
        df=df.set_index('ts').loc[te.ts].reset_index();df['fold']=fold
        assert np.allclose(df.gross_weight_t,te.gross_weight_t,atol=1e-10,rtol=0)
        assert df.date.tolist()==te.date.tolist()
        assert np.allclose(df.T_plate_mean,te.T_plate_mean,atol=1e-10,rtol=0)
        assert df.axle_type.tolist()==te.axle_type.tolist()
        for col in settings['models']:assert np.isfinite(df[col]).all() and (df[col]>0).all(),(family,col)
        # Only after verifying saved metadata, normalize harmless CSV float
        # round-off to the same source values for cross-family keyed joins.
        for col in ['gross_weight_t','T_plate_mean']:df[col]=te[col].to_numpy()
        frames.append(df[META+settings['models']]);inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    out=pd.concat(frames,ignore_index=True)
    assert out.ts.is_unique and len(out)==expected_count
    return out,{'family':family,'status':'complete','n':len(out),'files':inputs}

def bootstrap_day_weights(d,reps,seed=641):
    """Counts for a paired, fold-stratified cluster bootstrap, not row bootstrap."""
    rng=np.random.default_rng(seed);keys=d[['fold','date']].drop_duplicates().sort_values(['fold','date'])
    counts=np.zeros((reps,len(keys)),int)
    for fold in keys.fold.unique():
        ix=np.flatnonzero(keys.fold.to_numpy()==fold)
        if len(ix)<2:raise ValueError('At least two evaluated days per fold are required for this stratified day-cluster bootstrap')
        draw=rng.choice(ix,size=(reps,len(ix)),replace=True)
        for j in ix:counts[:,j]=(draw==j).sum(axis=1)
    mapping={(int(r.fold),r.date):i for i,r in keys.reset_index(drop=True).iterrows()}
    groups=np.array([mapping[(int(f),date)] for f,date in zip(d.fold,d.date)])
    n=np.bincount(groups,minlength=len(keys));return counts,groups,n

def intervals(d,model_columns,reps):
    counts,group,n=bootstrap_day_weights(d,reps);den=counts@n;ape={c:100*np.abs(d[c].to_numpy()-d.gross_weight_t.to_numpy())/d.gross_weight_t.to_numpy() for c in model_columns}
    draws={c:counts@np.bincount(group,weights=a,minlength=len(n))/den for c,a in ape.items()}
    rows=[]
    for a,b,meaning in PAIRS:
        if a in ape and b in ape:
            diff=draws[a]-draws[b];rows.append(dict(model_with=a,model_without=b,contrast=meaning,n=len(d),days=len(n),delta_MAPE_pp=float((ape[a]-ape[b]).mean()),ci95_low_pp=float(np.quantile(diff,.025)),ci95_high_pp=float(np.quantile(diff,.975)),bootstrap_replicates=reps,sign='Negative favors model_with',interval_scope='Conditional on fitted models; days resampled within outer fold'))
    cis={c:tuple(np.quantile(v,[.025,.975])) for c,v in draws.items()}
    comparisons=[]
    if 'base' in ape:
        for name in model_columns:
            if name=='base':continue
            diff=draws[name]-draws['base'];comparisons.append(dict(model=name,reference='base',n=len(d),days=len(n),delta_MAPE_pp=float((ape[name]-ape['base']).mean()),ci95_low_pp=float(np.quantile(diff,.025)),ci95_high_pp=float(np.quantile(diff,.975)),bootstrap_replicates=reps,interpretation='Comparison of prediction procedures, not a matched temperature/feature intervention; negative favors model'))
    return rows,cis,comparisons

def plots(d,groups,figdir):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    for family,columns in groups.items():
        nc=3 if len(columns)>2 else 2;nr=int(np.ceil(len(columns)/nc))
        fig,axes=plt.subplots(nr,nc,figsize=(4.0*nc,3.7*nr),squeeze=False)
        for ax,name in zip(axes.ravel(),columns):
            ax.scatter(d.gross_weight_t,d[name],s=10,alpha=.45,edgecolors='none')
            lim=max(d.gross_weight_t.max(),d[name].max())*1.03;ax.plot([0,lim],[0,lim],color='black',lw=1)
            ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Reference mass (t)',ylabel='Predicted mass (t)',title=DISPLAY.get(name,name))
            ax.text(.04,.96,f'MAPE {metrics(d.gross_weight_t.to_numpy(),d[name].to_numpy())["MAPE"]:.2f}%\nn = {len(d)}',transform=ax.transAxes,va='top')
        for ax in axes.ravel()[len(columns):]:ax.set_visible(False)
        fig.suptitle(f'{family}: all {d.fold.nunique()} retrospective forward folds',y=1-.08/fig.get_figheight())
        fig.tight_layout(rect=(0,0,1,1-.38/fig.get_figheight()));fig.savefig(figdir/f'summary_{family}_scatter.png',dpi=200);fig.savefig(figdir/f'summary_{family}_scatter.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,len(groups),figsize=(5*len(groups),4.2),squeeze=False)
    for ax,(family,columns) in zip(axes.ravel(),groups.items()):
        for name in columns:
            a=np.sort(100*np.abs(d[name]-d.gross_weight_t)/d.gross_weight_t);ax.plot(a,np.arange(1,len(a)+1)/len(a),label=DISPLAY.get(name,name),lw=1.4)
        ax.axvline(10,color='black',ls=':',lw=1);ax.set(xlabel='Absolute percentage error (%)',ylabel='Empirical cumulative proportion',title=family,xlim=(0,100),ylim=(0,1));ax.legend(fontsize=7,loc='lower right')
    fig.tight_layout();fig.savefig(figdir/'summary_ape_ecdf.png',dpi=200);fig.savefig(figdir/'summary_ape_ecdf.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,len(groups),figsize=(5*len(groups),4.2),squeeze=False)
    bins=[-np.inf,25,30,35,40,np.inf]
    for ax,(family,columns) in zip(axes.ravel(),groups.items()):
        for name in columns:
            dd=d.assign(ape=100*np.abs(d[name]-d.gross_weight_t)/d.gross_weight_t,bin=pd.cut(d.T_plate_mean,bins))
            agg=dd.groupby('bin',observed=True).agg(T=('T_plate_mean','mean'),MAPE=('ape','mean'),n=('ape','size'))
            ax.plot(agg['T'],agg.MAPE,marker='o',ms=3,label=DISPLAY.get(name,name))
        ax.set(xlabel='Observed plate temperature (°C)',ylabel='MAPE (%)',title=family);ax.legend(fontsize=7)
    fig.suptitle('Descriptive temperature bins; vehicle mix and time are not controlled');fig.tight_layout();fig.savefig(figdir/'summary_temperature_errors.png',dpi=200);fig.savefig(figdir/'summary_temperature_errors.pdf');plt.close(fig)
    # Fixed explanatory panels, chosen by methodological role, never by score.
    # A 6.6-inch canvas keeps typography readable in a single-column Word page.
    focus=['base','thermal','forward_temperature','tabpfn_physics_temperature_mape_grid']
    if all(c in d for c in focus):
        fig,axes=plt.subplots(2,2,figsize=(6.6,6.1),squeeze=False)
        for ax,name in zip(axes.ravel(),focus):
            ax.scatter(d.gross_weight_t,d[name],s=7,alpha=.45,edgecolors='none')
            lim=max(d.gross_weight_t.max(),d[name].max())*1.03;ax.plot([0,lim],[0,lim],color='black',lw=.8)
            ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Reference mass (t)',ylabel='Prediction (t)',title=DISPLAY[name])
            ax.text(.04,.96,f'MAPE {metrics(d.gross_weight_t.to_numpy(),d[name].to_numpy())["MAPE"]:.2f}%',transform=ax.transAxes,va='top',fontsize=8)
        fig.tight_layout();fig.savefig(figdir/'paper_fixed_role_scatter.png',dpi=300);fig.savefig(figdir/'paper_fixed_role_scatter.pdf');plt.close(fig)

def audit_artifacts(protocol,complete_families,d):
    """Independent selected-config and inference-schema checks; never refit."""
    findings=[]
    forbidden=['gross_weight_t','plate','band','axle_sum_t','sum_minus_gross','ts','date']+[f'axle{k}_t' for k in range(1,9)]
    if 'main' in complete_families:
        for i,split in enumerate(protocol['outer_folds'],1):
            selected=json.loads((RESULTS_DIR/f'fold{i}_selected.json').read_text());scores=pd.read_csv(RESULTS_DIR/f'fold{i}_inner_scores.csv')
            variants=dict(selected);variants['thermal_no_correction']=dict(selected['thermal'],calibration=0);variants['thermal_no_temperature']=dict(selected['thermal'],calibration=0,temperature='none')
            for family,cfg in selected.items():assert scores[scores.family==family].sort_values('MAPE',kind='stable').iloc[0]['name']==cfg['name']
            te=d[d.date.between(split['test_start'],split['test_end'])];tr=d[d.date<=split['train_end']]
            saved=pd.read_csv(RESULTS_DIR/f'fold{i}_predictions.csv').set_index('ts').loc[te.ts]
            for name,cfg in variants.items():
                model=joblib.load(RESULTS_DIR/f'fold{i}_{name}.joblib');assert model.cfg==cfg
                assert not set(model.columns).intersection(forbidden)
                clean=te.drop(columns=[c for c in forbidden if c in te]);pred=model.predict(clean)
                error=float(np.max(np.abs(pred-saved[name].to_numpy())));assert error<1e-8
                if model.calibrator is not None:
                    assert set(model.calibrator.training_groups_)==set(tr.date)
                    assert not set(model.calibrator.training_groups_).intersection(te.date)
                    for cross in model.calibrator.outer_folds_:assert not set(cross['train_groups']).intersection(cross['heldout_groups'])
                findings.append(dict(family='main',fold=i,model=name,selected_by_inner_scores=True,max_serialization_error=error,no_forbidden_feature=True,inference_without_mass_ids_dates=True,n_features=len(model.columns),selected_feature_count=len(model.keep)))
    if 'tabpfn' in complete_families:
        for i,split in enumerate(protocol['outer_folds'],1):
            folder=fold_folder('tabpfn',i)
            saved=pd.read_csv(folder/f'fold{i}_predictions.csv')
            for setting in PFN_SETTINGS:
                grid=np.load(folder/f'fold{i}_tabpfn_{setting}_quantiles.npz',allow_pickle=False)
                assert grid['ts'].tolist()==saved.ts.tolist();z=np.asarray(grid['log_mass_quantiles'],dtype=float);q=grid['quantile_levels']
                assert np.allclose(q,(np.arange(41)+.5)/41,rtol=0,atol=1e-14)
                assert z.shape==(len(saved),41) and (np.diff(z,axis=1)>=-1e-6).all()
                mass=np.sort(np.exp(z),axis=1);w=1/mass;ix=np.argmax(np.cumsum(w,axis=1)>=w.sum(axis=1)[:,None]/2,axis=1)
                readouts={'median':np.exp(z[:,20]),'mape_grid':mass[np.arange(len(mass)),ix]}
                for readout,pred in readouts.items():
                    error=float(np.max(np.abs(pred-saved[f'tabpfn_{setting}_{readout}'])));assert error<1e-8
                    if readout=='mape_grid':
                        for j in range(len(mass)):
                            risk=np.mean(np.abs(mass[j][:,None]-mass[j][None,:])/mass[j][None,:],axis=1)
                            assert risk[ix[j]]<=risk.min()+1e-10
                    findings.append(dict(family='tabpfn',fold=i,model=f'tabpfn_{setting}_{readout}',max_quantile_readout_error=error,quantile_schema_correct=True,discrete_MAPE_optimal_verified=readout=='mape_grid'))
    report=dict(status='pass',checks=findings,static_source_findings=[
        'run_experiments fits imputers/scalers/MI and thermal calibration only on each training argument; main choices use inner validation MAPE within declared family.',
        'PFN feature_frame uses BASE, fixed type one-hots, optional temperature and a fixed physics descriptor whitelist; gross mass enters model.fit(log y) only. Test labels are accessed after predictions to report errors.',
        'All methods are assisted/typed: speed, axle count, type and supplied response windows are not inferred solely from the five acceleration traces.',
        'GroupKFold thermal nuisances use held-out days within the outer training period. This is grouped cross-fitting, not online chronological cross-fitting; no outer test day enters it.',
        'PFN inference uses batch test covariates; this is a batch evaluation. No inference label is passed. Equivalence to one-event-online prediction is not claimed.',
        'Advanced waveform extraction is per event and reads only timing/window/speed/axle metadata; no population fitting or reference mass is used.',
        'Current instantaneous environmental measurements are assumed available at passage; previously constructed memory uses completed observed hours only.',
        'Month-wide prior inspection makes this retrospective methodology evaluation; no new untouched prospective-test claim is supported.'
    ])
    (AUDIT_DIR/'v2_validation_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

def main():
    global RESULTS_DIR,AUDIT_DIR
    ap=argparse.ArgumentParser();ap.add_argument('--bootstrap',type=int,default=5000);ap.add_argument('--require-all',action='store_true')
    ap.add_argument('--dataset',type=Path,default=DEFAULT_DS);ap.add_argument('--advanced',type=Path,default=OUT/'data'/'advanced_features.csv')
    ap.add_argument('--baseline',type=Path,help='Optional regenerated 14-feature CSV')
    ap.add_argument('--waveforms',type=Path,default=OUT/'data'/'waveform_features.csv');ap.add_argument('--protocol',type=Path,default=OUT/'protocol.json')
    ap.add_argument('--results',type=Path,default=OUT/'results',help='Input result folder with per-fold files and tabpfn subfolder')
    ap.add_argument('--output',type=Path,default=OUT,help='Output root for results/summary_*, figures/summary_* and audit/v2_validation_audit.json')
    args=ap.parse_args()
    if args.bootstrap<1000:ap.error('Use at least 1000 bootstrap draws for the reported percentile intervals')
    RESULTS_DIR=args.results;AUDIT_DIR=args.output/'audit'
    result=args.output/'results';figdir=args.output/'figures'
    for folder in [result,figdir,AUDIT_DIR]:folder.mkdir(exist_ok=True,parents=True)
    protocol=json.loads(args.protocol.read_text());expected=load_data(args.dataset,args.advanced,args.waveforms,args.baseline);validate_protocol(expected,protocol);frames=[];status=[];groups={}
    for family,spec in FAMILIES.items():
        frame,info=read_complete(family,spec,protocol,expected);status.append(info)
        if frame is not None:frames.append(frame);groups[family]=spec['models']
    if args.require_all and any(s['status']!='complete' for s in status):raise RuntimeError('Incomplete family: '+json.dumps(status))
    if not frames:raise RuntimeError('No complete families yet')
    data=frames[0]
    for frame in frames[1:]:
        assert data[META].equals(frame[META]),'Cross-family reference schema/order mismatch'
        data=data.merge(frame,on=META,validate='one_to_one')
    models=[m for family in groups.values() for m in family];pairs,cis,comparisons=intervals(data,models,args.bootstrap)
    rows=[];byfold=[];bytype=[];byt=[]
    for name in models:
        rows.append(dict(model=name,**metrics(data.gross_weight_t.to_numpy(),data[name].to_numpy()),MAPE_ci95_low=cis[name][0],MAPE_ci95_high=cis[name][1],observed_MAPE_below10=bool(metrics(data.gross_weight_t.to_numpy(),data[name].to_numpy())['MAPE']<10)))
        for fold,g in data.groupby('fold'):byfold.append(dict(model=name,fold=fold,**metrics(g.gross_weight_t.to_numpy(),g[name].to_numpy())))
        for kind,g in data.groupby('axle_type'):bytype.append(dict(model=name,axle_type=kind,**metrics(g.gross_weight_t.to_numpy(),g[name].to_numpy())))
        for interval,g in data.groupby(pd.cut(data.T_plate_mean,[-np.inf,25,30,35,40,np.inf]),observed=True):byt.append(dict(model=name,temperature_bin=str(interval),temperature_mean=float(g.T_plate_mean.mean()),**metrics(g.gross_weight_t.to_numpy(),g[name].to_numpy())))
    for label,values in [('metrics',rows),('by_fold',byfold),('by_type',bytype),('by_temperature',byt),('paired_temperature_effects',pairs),('vs_base',comparisons)]:pd.DataFrame(values).to_csv(result/f'summary_{label}.csv',index=False)
    data.to_csv(result/'summary_all_predictions.csv',index=False);plots(data,groups,figdir)
    manifest=dict(status='complete' if len(groups)==len(FAMILIES) else 'partial',families=status,n=len(data),days=data.date.nunique(),bootstrap_replicates=args.bootstrap,bootstrap_seed=641,aggregation='Event-weighted pooled metrics; never average fold MAPEs unweighted.',selection_rule='Main family configs selected on each inner validation only. Forward uncertainty/prior settings selected on inner validation. PFN configs/readouts fixed. All predeclared families/readouts retained; no outer-score-selected primary winner.',inference_scope='Retrospective within-month forward validation, not prospective unseen external validation. Bootstrap conditions on fitted models and resamples days within fold; between-day serial dependence and model-fitting uncertainty are not modeled.',temperature_contrasts='Matched configuration comparisons within method only. Independently selected base/advanced/thermal families are not pure feature interventions.',threshold='A row below 10% establishes only the recorded retrospective aggregate. It is neither a guarantee nor permission to choose a primary model after seeing outer scores.',any_observed_below10=any(r['observed_MAPE_below10'] for r in rows))
    audit=audit_artifacts(protocol,groups,expected);manifest['artifact_audit_status']=audit['status'];manifest['artifact_audit_checks']=len(audit['checks'])
    (result/'summary_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(pairs).to_string(index=False));print('STATUS',manifest['status'])

if __name__=='__main__':main()
