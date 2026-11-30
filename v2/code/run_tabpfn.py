"""Offline TabPFN v2 comparison on protocol-defined forward folds.

Configurations are fixed before outer evaluation, with no outer-fold selection.
The MAPE decision minimizes the finite 41-point equal-probability quantile-grid
risk, not the unknown true conditional risk. No labels are passed to inference.
"""
from __future__ import annotations
import os
for key,value in {'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
                  'DISABLE_TELEMETRY':'1','TABPFN_DISABLE_TELEMETRY':'1',
                  'DO_NOT_TRACK':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                  'OPENBLAS_NUM_THREADS':'2','TABPFN_ALLOW_CPU_LARGE_DATASET':'1'}.items():
    os.environ[key]=value
import argparse,gc,hashlib,json,platform,socket,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch,sklearn,tabpfn
from tabpfn import TabPFNRegressor
import tabpfn.model.loading as pfn_loading
from run_experiments import load_data,metrics,BASE,ROOT,DEFAULT_DS
from thermal_calibration import ThermalCalibrator,LEGACY_AMPLITUDES,DEFAULT_SHAPE

VERSION='1.0.0'
TYPE_COLUMNS=[f'type_{t}' for t in [11,12,157,115,1127,112,15,127,155,125]]
TEMPERATURE_COLUMNS=['T_plate_mean','T_air','thermal_contrast','T_plate_range']
PHYSICS_COLUMNS=(
    ['p_event_rms_total','p_event_square_integral','p_noise_rms_total',
     'p_cov_snr_trace','p_cov_effective_rank','p_white_effective_rank',
     'p_cov_eigenfraction1','p_cov_eigenfraction2','p_white_eigenfraction1',
     'p_white_first_eigenvalue','p_noise_condition']+
    [f'p_mode_channel{k}_share' for k in range(11,15)]+
    ['p_env_area','p_spatial_env_area','p_group_area_cv','p_group_peak_cv',
     'p_front_rear_area_ratio','p_peak_span_m','p_envelope_width10_90_m',
     'p_selected_peak_count','p_peak_count_error','p_boundary_to_peak_ratio']+
    [f'p_group{g}_{stat}' for g in [1,2] for stat in ['area','peak','spatial_center','area_fraction','next_gap_m']]+
    [f'p_mode{k}_{stat}' for k in [1,2] for stat in ['frequency_hz','width_hz','band_rms','snr']]+
    [f'p_pair{a}_{b}_coherence80_200' for a,b in [(11,12),(12,13),(13,14),(14,15),(11,15)]]+
    ['p_tf64ms_time_entropy','p_ringdown_decay_per_s','p_ringdown_fit_r2','p_ringdown_valid'])
QUANTILES=((np.arange(41)+.5)/41).tolist()
CONFIGS=[dict(name='tabpfn_none',temperature=False,calibration=0.,physics=False),
         dict(name='tabpfn_temperature',temperature=True,calibration=0.,physics=False),
         dict(name='tabpfn_calibrated05',temperature=True,calibration=.5,physics=False),
         dict(name='tabpfn_physics_none',temperature=False,calibration=0.,physics=True),
         dict(name='tabpfn_physics_temperature',temperature=True,calibration=0.,physics=True)]


def block_network():
    """Fail closed even if a future dependency tries to fetch a model."""
    def forbidden(*args,**kwargs):
        raise RuntimeError('Network access is disabled for this local experiment')
    socket.create_connection=forbidden
    socket.socket.connect=forbidden
    socket.socket.connect_ex=forbidden
    pfn_loading.download_model=forbidden


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decision_from_log_quantiles(log_quantiles):
    """Weighted median solves sum_q |a-m_q|/m_q for m_q=exp(z_q)."""
    z=np.asarray(log_quantiles,dtype=float)
    if z.ndim!=2 or z.shape[1]!=41 or not np.isfinite(z).all():
        raise ValueError('Expected finite (n,41) log-mass quantile matrix')
    if (np.diff(z,axis=1)<-1e-6).any():
        raise ValueError('Quantile predictions are not monotone')
    mass=np.exp(z)
    if not np.isfinite(mass).all() or np.any(mass<=0):
        raise ValueError('Exponentiated quantiles must be finite positive masses')
    order=np.argsort(mass,axis=1,kind='stable')
    sorted_mass=np.take_along_axis(mass,order,axis=1)
    reciprocal=1/sorted_mass
    cumulative=np.cumsum(reciprocal,axis=1)
    ix=np.argmax(cumulative>=cumulative[:,-1,None]/2,axis=1)
    weighted=sorted_mass[np.arange(len(z)),ix]
    median=mass[:,20]  # midpoint grid q_20=(20+.5)/41=.5
    return median,weighted,mass


def covariates(d):
    # Explicit whitelist prevents reference mass, axle loads and identifiers
    # from reaching either the calibrator or the prediction feature builder.
    columns=list(dict.fromkeys(BASE+TYPE_COLUMNS+TEMPERATURE_COLUMNS+PHYSICS_COLUMNS+
                               DEFAULT_SHAPE+['axle_type','speed_kmh','date']))
    return d[[c for c in columns if c in d]].copy()


def feature_frame(d,cfg,corrected=None):
    columns=BASE+TYPE_COLUMNS+(PHYSICS_COLUMNS if cfg['physics'] else [])+(TEMPERATURE_COLUMNS if cfg['temperature'] else [])
    x=d[columns].copy()
    if corrected is not None:
        for col in LEGACY_AMPLITUDES:x[col]=corrected[col]
    for col in LEGACY_AMPLITUDES:
        x[col]=np.log(np.maximum(pd.to_numeric(x[col],errors='coerce'),1e-15))
    x=x.apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    # Missing features remain missing: TabPFN fits preprocessing on training
    # rows. No median, scale or feature selection is fitted on future rows.
    return x


def verify_grid_decision():
    z=np.tile(np.log(np.geomspace(.8,40,41)),(3,1))+np.array([0,.1,-.2])[:,None]
    median,weighted,mass=decision_from_log_quantiles(z)
    candidate_risk=np.mean(np.abs(mass[:,:,None]-mass[:,None,:])/mass[:,None,:],axis=2)
    selected_risk=np.mean(np.abs(weighted[:,None]-mass)/mass,axis=1)
    if not np.allclose(selected_risk,np.min(candidate_risk,axis=1),rtol=1e-12,atol=1e-12):
        raise AssertionError('Discrete weighted-median MAPE decision check failed')
    return {'passed':True,'n_quantiles':41,'median_quantile':QUANTILES[20],
            'definition':'Exact minimizer of finite equal-probability 41-mass-grid MAPE risk; approximation to fitted posterior risk'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=DEFAULT_DS)
    ap.add_argument('--waveforms',type=Path,default=ROOT/'v2'/'data'/'waveform_features.csv')
    ap.add_argument('--baseline',type=Path,help='Regenerated baseline feature CSV')
    ap.add_argument('--advanced',type=Path,default=ROOT/'v2'/'data'/'advanced_features.csv')
    ap.add_argument('--protocol',type=Path,default=ROOT/'v2'/'protocol.json')
    ap.add_argument('--model',type=Path,default=ROOT/'v2'/'models'/'tabpfn-v2-regressor-v2_default.ckpt')
    ap.add_argument('--output',type=Path,default=ROOT/'v2'/'results'/'tabpfn')
    ap.add_argument('--estimators',type=int,default=2)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--smoke',action='store_true',help='API check: 50 time-spread training rows and 8 test rows, first fold only')
    ap.add_argument('--fold',type=int,help='Execute one 1-based protocol fold')
    args=ap.parse_args()
    if not args.model.is_file():raise FileNotFoundError(f'Local checkpoint required: {args.model}')
    if args.estimators<1 or args.threads<1:ap.error('Positive estimators and threads required')
    if args.smoke:args.output=args.output/'smoke'
    args.output.mkdir(parents=True,exist_ok=True)
    block_network();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    log_path=args.output/'run.jsonl'
    def log(event,**data):
        line=json.dumps(dict(event=event,**data),ensure_ascii=False)
        print(line,flush=True)
        with log_path.open('a',encoding='utf8') as handle:handle.write(line+'\n')
    protocol=json.loads(args.protocol.read_text(encoding='utf8'))
    manifest={'complete':False,'version':VERSION,'smoke':args.smoke,
        'network_disabled':True,'checkpoint':str(args.model.resolve()),'checkpoint_sha256':sha256(args.model),
        'source_sha256':sha256(__file__),'protocol_sha256':sha256(args.protocol),
        'calibrator_source_sha256':sha256(Path(__file__).with_name('thermal_calibration.py')),
        'configs':CONFIGS,'quantiles':QUANTILES,'estimators':args.estimators,'threads':args.threads,
        'random_state':43,'fit_target':'log(gross_weight_t)','fold_selection':'fixed, no outer tuning',
        'feature_columns':{'base':BASE+TYPE_COLUMNS,'temperature':TEMPERATURE_COLUMNS,'physics_extra':PHYSICS_COLUMNS},
        'physics_subset_rule':'52 fixed family-balanced descriptors, specified before any TabPFN outer result; no outcome-based feature selection',
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
                    'torch':torch.__version__,'sklearn':sklearn.__version__,'tabpfn':tabpfn.__version__},
        'grid_decision_check':verify_grid_decision(),
        'limits_note':'TABPFN_ALLOW_CPU_LARGE_DATASET=1 permits >1000 CPU rows; pretraining-limit checks remain enabled for future larger datasets',
        'caveat':'Retrospective fixed forward evaluation; this month was inspected previously. Grid risk is not true posterior risk.'}
    manifest_path=args.output/'manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    log('start',versions=manifest['versions'],smoke=args.smoke)
    start=time.time();d=load_data(args.dataset,advanced=args.advanced,waveforms=args.waveforms,baseline=args.baseline)
    fold_rows=[];all_predictions=[]
    try:
        for fold,split in enumerate(protocol['outer_folds'],1):
            if args.fold is not None and fold!=args.fold:continue
            if args.smoke and fold!=1:continue
            training=d.loc[d.date<=split['train_end']].copy()
            future=d.loc[d.date.between(split['test_start'],split['test_end'])].copy()
            if args.smoke:
                training=training.iloc[np.linspace(0,len(training)-1,min(50,len(training))).astype(int)].copy()
                future=future.iloc[np.linspace(0,len(future)-1,min(8,len(future))).astype(int)].copy()
            if training.empty or future.empty:raise ValueError(f'Empty train/test fold {fold}')
            if training.date.max()>=future.date.min():raise ValueError('Temporal ordering violated')
            y_train=training.gross_weight_t.to_numpy(float)
            train_x=covariates(training);test_x=covariates(future)
            preds=future[['ts','date','gross_weight_t','axle_type','T_plate_mean']].copy()
            preds.insert(0,'fold',fold)
            log('fold_start',fold=fold,n_train=len(training),n_test=len(future),split=split)
            for cfg in CONFIGS:
                run_start=time.time();corrected_train=corrected_test=None
                if cfg['calibration']:
                    cal=ThermalCalibrator(amplitude_columns=LEGACY_AMPLITUDES,
                                          strength=cfg['calibration'],thermal_mode='instant')
                    corrected_train=cal.fit_transform(train_x,y_train,groups=train_x.date.to_numpy())
                    corrected_test=cal.transform(test_x)
                    (args.output/f'fold{fold}_calibration.json').write_text(json.dumps(cal.diagnostics_,indent=2),encoding='utf8')
                xtr=feature_frame(train_x,cfg,corrected_train)
                xte=feature_frame(test_x,cfg,corrected_test)
                model=TabPFNRegressor(model_path=args.model,device='cpu',n_estimators=args.estimators,
                    n_jobs=1,random_state=43,ignore_pretraining_limits=False,
                    inference_precision=torch.float32,fit_mode='fit_preprocessors')
                log('fit_start',fold=fold,model=cfg['name'],n_features=xtr.shape[1])
                model.fit(xtr,np.log(y_train))
                log('predict_start',fold=fold,model=cfg['name'],fit_seconds=time.time()-run_start)
                quantile_list=model.predict(xte,output_type='quantiles',quantiles=QUANTILES)
                z=np.column_stack(quantile_list)
                median,grid,mass_grid=decision_from_log_quantiles(z)
                # Test labels are accessed only after all predictions have been
                # formed, for reporting errors; neither estimator sees them.
                y_test=future.gross_weight_t.to_numpy(float)
                for decision,values in [('median',median),('mape_grid',grid)]:
                    name=cfg['name']+'_'+decision;preds[name]=values
                    row=dict(fold=fold,model=name,n_train=len(training),**metrics(y_test,values),seconds=time.time()-run_start)
                    fold_rows.append(row);log('result',**row)
                np.savez_compressed(args.output/f'fold{fold}_{cfg["name"]}_quantiles.npz',
                    ts=future.ts.to_numpy(dtype=str),quantile_levels=np.array(QUANTILES),log_mass_quantiles=z)
                preds.to_csv(args.output/f'fold{fold}_predictions.csv',index=False)
                pd.DataFrame(fold_rows).to_csv(args.output/'fold_metrics.csv',index=False)
                del model;gc.collect()
            all_predictions.append(preds)
        if not all_predictions:raise ValueError('No folds selected')
        pooled=pd.concat(all_predictions,ignore_index=True)
        rows=[]
        for cfg in CONFIGS:
            for decision in ['median','mape_grid']:
                name=cfg['name']+'_'+decision
                rows.append(dict(model=name,**metrics(pooled.gross_weight_t.to_numpy(),pooled[name].to_numpy())))
        pooled.to_csv(args.output/'pooled_predictions.csv',index=False)
        pd.DataFrame(rows).to_csv(args.output/'pooled_metrics.csv',index=False)
        manifest.update(complete=True,n_evaluated=len(pooled),folds=sorted(pooled.fold.unique().tolist()),
                        runtime_seconds=time.time()-start,predictions_sha256=sha256(args.output/'pooled_predictions.csv'))
        manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
        log('complete',runtime_seconds=manifest['runtime_seconds'],pooled_metrics=rows)
    except Exception:
        log('error',traceback=traceback.format_exc());raise


if __name__=='__main__':main()
