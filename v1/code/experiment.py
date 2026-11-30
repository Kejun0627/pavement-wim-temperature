"""Temperature-aware WIM experiments. All selection precedes final test evaluation.
Run --stage development, then --stage final. Source data are never overwritten.
The default protocol uses Oct 1-18 train,19-21 validation,22-24 calibration,25-31 test.
"""
from pathlib import Path
import argparse, json, hashlib, time, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import joblib

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('WIM_V1_OUTPUT', ROOT/'v1'))
DS=Path(os.environ.get('WIM_DATASET', ROOT/'WIM数据集_2026-08-04'/'WIM数据集_2026-08-04'))
DEFAULT_CUTOFFS='2023-10-18,2023-10-21,2023-10-24'
BASE=['imp_v','imp_env','imp_per_axle','v_peak','dur_ms','axpk_gap','axpk_n','fwhm','mean_amp','sb4','ent_n','P_west','v_kmh','n_axle']
THERM=['T_plate_mean','T_air','thermal_contrast','thermal_delta6','thermal_age','thermal_missing']

def thermal_features(events, hourly):
    # Discard values interpolated in the source; only hours with real observations.
    observed=hourly.loc[hourly.n_veh.notna() & (hourly.n_veh>0),['hour','T_plate_mean']].copy()
    observed['available']=pd.to_datetime(observed.hour)+pd.Timedelta(hours=1)
    observed=observed.sort_values('available')
    # Continuous-time low-pass over irregularly spaced observed hourly medians.
    mem=[]; state=None; last=None
    for row in observed.itertuples():
        if state is None: state=float(row.T_plate_mean)
        else:
            dt=(row.available-last).total_seconds()/3600
            a=np.exp(-dt/6)
            state=a*state+(1-a)*float(row.T_plate_mean)
        mem.append(state); last=row.available
    observed['memory6']=mem
    e=events[['ts','T_plate_mean','T_air']].copy(); e['timestamp']=pd.to_datetime(e.ts)
    joined=pd.merge_asof(e.sort_values('timestamp'), observed[['available','memory6']],left_on='timestamp',right_on='available',direction='backward')
    joined['thermal_contrast']=joined.T_plate_mean-joined.T_air
    joined['thermal_delta6']=joined.T_plate_mean-joined.memory6
    joined['thermal_age']=(joined.timestamp-joined.available).dt.total_seconds()/3600
    joined['thermal_missing']=joined.memory6.isna().astype(float)
    # No future fill; training-fitted imputation handles the first hour.
    return joined[['ts','thermal_contrast','thermal_delta6','thermal_age','thermal_missing','available']]

def load_data():
    # Reuse the same strict event and temperature contract for both releases.
    sys.path.append(str(ROOT/'v2'/'code'))
    from wim_data import load_dataset
    waveforms=Path(os.environ.get('WIM_WAVEFORMS', OUT/'data'/'waveform_features.csv'))
    d=load_dataset(DS, None, waveforms, os.environ.get('WIM_BASELINE') or None)
    cutoffs=[pd.Timestamp(x) for x in os.environ.get('WIM_V1_CUTOFFS',DEFAULT_CUTOFFS).split(',')]
    if len(cutoffs)!=3 or not cutoffs[0]<cutoffs[1]<cutoffs[2]:
        raise ValueError('Specify three increasing cutoff dates: train, validation, calibration')
    dates=pd.to_datetime(d.date)
    d['day']=d.date
    d['split']=np.select([dates<=x for x in cutoffs],['train','validation','calibration'],default='test')
    counts=d.split.value_counts()
    if any(counts.get(split,0)<n for split,n in [('train',2),('validation',2),('calibration',9),('test',2)]):
        raise ValueError(f'Insufficient observations in one or more temporal partitions: {counts.to_dict()}')
    return d

def unseen_plate_mask(train, test):
    if 'plate' not in train or 'plate' not in test:
        return np.zeros(len(test),dtype=bool)
    return test.plate.notna() & ~test.plate.isin(train.plate.dropna())

def is_amplitude(c):
    return c.startswith('w_') and (c.endswith(('_rms','_rms_net','_rms_l2','_rms_net_l2','_env_area','_abs_area','_env_peak','_peak','_env_area_sum','_env_area_max','_env_area_l2'))) and not c.endswith('_hz')

def design(d,scope,temperature='memory',shape=False):
    prefixes=('w_auto_','w_full_','w_noise_') if scope=='sensor' else ('w_',)
    cols=[c for c in d if c.startswith(prefixes)]
    if scope=='sensor': cols=[c for c in cols if 'evt' not in c]
    akey='w_auto_env_area_l2' if scope=='sensor' else 'w_evt_env_area_l2'
    A=np.maximum(d[akey].to_numpy(float),1e-15)
    x=d[cols].copy()
    if shape:
        for c in cols:
            if is_amplitude(c): x[c]=np.log(np.maximum(d[c].to_numpy(float)/A,1e-15))
    else:
        for c in cols:
            if is_amplitude(c): x[c]=np.log(np.maximum(d[c],1e-15))
    if scope!='sensor':
        x['log_speed']=np.log(d.speed_kmh); x['n_axle']=d.n_axle
    if scope=='typed':
        for c in d:
            if c.startswith('type_'): x[c]=d[c]
    if temperature!='none':
        selected=['T_plate_mean','T_air','thermal_contrast'] if temperature=='instant' else THERM
        for c in selected:x[c]=d[c]
    return x.replace([np.inf,-np.inf],np.nan), np.log(A)

def metrics(y,p):
    e=p-y; ape=100*np.abs(e)/y
    return dict(n=len(y),MAPE=float(ape.mean()),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(r2_score(y,p)),within5=float(np.mean(ape<=5)*100),within10=float(np.mean(ape<=10)*100),medianAPE=float(np.median(ape)),bias=float(e.mean()))

class WeightModel:
    def __init__(self,cfg): self.cfg=cfg
    def matrix(self,d):
        c=self.cfg
        if c['kind']=='baseline': return d[BASE].copy(),np.zeros(len(d))
        if c['kind']=='vehicle':
            cols=['speed_kmh','n_axle']+[k for k in d if k.startswith('type_')]
            return d[cols].copy(),np.zeros(len(d))
        return design(d,c['scope'],c.get('temperature','memory'),shape=c['kind']=='equivariant')
    def fit(self,d):
        c=self.cfg; x,a=self.matrix(d); self.columns=list(x)
        self.imputer=SimpleImputer(strategy='median'); x=self.imputer.fit_transform(x)
        y=d.gross_weight_t.to_numpy(float)
        target=y if c['kind']=='baseline' else np.log(y)-c.get('p',0)*a
        algo=c.get('algorithm','hgb')
        if c['kind']=='baseline':
            m=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=1/3,random_state=1,n_jobs=4)
        elif algo=='extra':m=ExtraTreesRegressor(n_estimators=400,min_samples_leaf=c.get('leaf',3),max_features=.8,random_state=42,n_jobs=4)
        elif algo=='cat':
            from catboost import CatBoostRegressor
            m=CatBoostRegressor(iterations=c.get('iterations',700),depth=c.get('depth',5),learning_rate=.035,l2_leaf_reg=5,loss_function='RMSE',random_seed=42,thread_count=4,verbose=False,allow_writing_files=False)
        elif algo=='ridge':m=make_pipeline(StandardScaler(),Ridge(alpha=c.get('alpha',100)))
        else:m=HistGradientBoostingRegressor(max_iter=300,learning_rate=.045,max_leaf_nodes=c.get('nodes',15),min_samples_leaf=20,l2_regularization=5,early_stopping=False,random_state=42)
        self.model=m.fit(x,target); return self
    def predict(self,d):
        x,a=self.matrix(d); z=self.model.predict(self.imputer.transform(x[self.columns]))
        return np.maximum(z,1e-6) if self.cfg['kind']=='baseline' else np.exp(np.clip(z+self.cfg.get('p',0)*a,-10,10))

def candidates():
    out=[dict(name='legacy_RF14',family='legacy_RF14',kind='baseline',scope='assisted')]
    out.append(dict(name='vehicle_prior',family='vehicle_prior',kind='vehicle',scope='typed',algorithm='cat'))
    for scope in ['sensor','assisted','typed']:
        for temp in ['none','instant','memory']:
            for algo in ['cat','extra']:
                for depth in ([4,6] if algo=='cat' else [3]):
                    family=f'{scope}_{temp}_flexible'
                    out.append(dict(name=f'{family}_{algo}{depth}',family=family,kind='flexible',scope=scope,temperature=temp,algorithm=algo,depth=depth,leaf=depth))
        for temp in ['none','instant','memory']:
            for p in [.25,.5,.75,1.,1.25]:
                family=f'{scope}_{temp}_equivariant'
                out.append(dict(name=f'{family}_p{p}',family=family,kind='equivariant',scope=scope,temperature=temp,algorithm='cat',depth=5,p=p))
    return out

def development(d):
    tr=d[d.split=='train']; va=d[d.split=='validation']; rows=[]; configs=candidates()
    (OUT/'results').mkdir(parents=True,exist_ok=True)
    (OUT/'results'/'protocol.json').write_text(json.dumps(dict(cutoffs=os.environ.get('WIM_V1_CUTOFFS',DEFAULT_CUTOFFS).split(','),selection_metric='validation MAPE',n_by_split=d.split.value_counts().to_dict(),candidate_count=len(configs),random_seed=42,thermal_memory_hours=6,test_used_in_selection=False),indent=2),encoding='utf8')
    for i,c in enumerate(configs):
        start=time.time(); model=WeightModel(c).fit(tr); p=model.predict(va)
        row=dict(**c,**metrics(va.gross_weight_t.to_numpy(),p),seconds=time.time()-start); rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/'results'/'validation_candidates.csv',index=False)
        print(f"{i+1}/{len(configs)} {c['name']} valMAPE={row['MAPE']:.3f}",flush=True)
    best={}
    for c in configs:
        family=c['family']; matches=[r for r in rows if r['family']==family]
        winner=min(matches,key=lambda r:r['MAPE'])
        best[family]=next(q for q in configs if q['name']==winner['name'])
    (OUT/'results'/'frozen_selection.json').write_text(json.dumps(best,indent=2),encoding='utf8')
    d[['ts','split']].to_csv(OUT/'results'/'split_manifest.csv',index=False)

def bootstrap_by_day(d,p1,p0,seed=123):
    rng=np.random.RandomState(seed); vals=[]; days=np.unique(d.day)
    y=d.gross_weight_t.to_numpy(); e1=100*np.abs(p1-y)/y;e0=100*np.abs(p0-y)/y
    for _ in range(2000):
        sampled=rng.choice(days,len(days),replace=True); ix=np.concatenate([np.flatnonzero(d.day.to_numpy()==k) for k in sampled])
        vals.append(np.mean(e1[ix]-e0[ix]))
    return dict(delta_MAPE_pp=float(np.mean(e1-e0)),CI95=np.percentile(vals,[2.5,97.5]).tolist(),resampling_unit='day',n_days=len(days))

def final(d):
    path=OUT/'results'/'frozen_selection.json'; selected=json.loads(path.read_text()); frozen_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    # Genuine thermal interventions: hold the selected memory model's p and
    # regression settings fixed while removing history or all thermal inputs.
    for scope in ['sensor','assisted','typed']:
        chosen=selected[f'{scope}_memory_equivariant']
        for temperature in ['none','instant']:
            selected[f'{scope}_{temperature}_matched']=dict(chosen,temperature=temperature)
    tr=d[d.split.isin(['train','validation'])]; ca=d[d.split=='calibration']; te=d[d.split=='test']
    result=[]; preds=te[['ts','day','gross_weight_t','T_plate_mean','axle_type']].copy(); predcal={}; models={}
    newplate=unseen_plate_mask(tr,te)
    bands=np.digitize(te.gross_weight_t,[2,4,8,15,25]); group_rows=[]
    for family,c in selected.items():
        m=WeightModel(c).fit(tr)
        p=m.predict(te); pc=m.predict(ca); models[family]=m; predcal[family]=pc
        row=dict(model=family,**metrics(te.gross_weight_t.to_numpy(),p)); result.append(row);preds[family]=p
        for label,mask in [('unseen_plate',newplate),('cold_lt20',te.T_plate_mean<20),('warm_ge28',te.T_plate_mean>=28)]+[(f'mass_band_{i}',bands==i) for i in range(6)]:
            if np.sum(mask)>1:group_rows.append(dict(model=family,subset=label,**metrics(te.gross_weight_t[mask].to_numpy(),p[np.asarray(mask)])))
        print(f"TEST {family}: {row['MAPE']:.3f}%",flush=True)
    # Split conformal: calibration was never used in fitting or model selection.
    intervals={}
    for family in selected:
        errors=np.abs(np.log(ca.gross_weight_t.to_numpy())-np.log(predcal[family])); rank=int(np.ceil((len(errors)+1)*.9))
        q=float(np.sort(errors)[min(rank,len(errors))-1]); p=preds[family].to_numpy();lo=p*np.exp(-q);hi=p*np.exp(q)
        preds[family+'_lo90']=lo;preds[family+'_hi90']=hi
        intervals[family]=dict(q=q,n_calibration=len(errors),coverage=float(np.mean((te.gross_weight_t>=lo)&(te.gross_weight_t<=hi))*100),mean_width_t=float(np.mean(hi-lo)),exchangeability_guarantee_applicable_to_time_shift=False)
    pd.DataFrame(result).to_csv(OUT/'results'/'test_metrics.csv',index=False);preds.to_csv(OUT/'results'/'test_predictions.csv',index=False)
    pd.DataFrame(group_rows).to_csv(OUT/'results'/'test_subgroups.csv',index=False)
    (OUT/'results'/'intervals.json').write_text(json.dumps(intervals,indent=2),encoding='utf8')
    comparisons={}
    for scope in ['sensor','assisted','typed']:
        for kind in ['flexible','equivariant']:
            a=f'{scope}_memory_{kind}';b=f'{scope}_none_{kind}'
            comparisons[a+'_vs_no_temperature']=bootstrap_by_day(te,preds[a].to_numpy(),preds[b].to_numpy())
        comparisons[scope+'_physics_vs_flexible']=bootstrap_by_day(te,preds[f'{scope}_memory_equivariant'].to_numpy(),preds[f'{scope}_memory_flexible'].to_numpy())
        for t in ['none','instant']:
            comparisons[scope+'_memory_vs_'+t+'_matched']=bootstrap_by_day(te,preds[f'{scope}_memory_equivariant'].to_numpy(),preds[f'{scope}_{t}_matched'].to_numpy())
    (OUT/'results'/'paired_bootstrap.json').write_text(json.dumps(comparisons,indent=2),encoding='utf8')
    for family in ['sensor_memory_equivariant','assisted_memory_equivariant','typed_memory_equivariant','sensor_memory_flexible','typed_memory_flexible']:
        joblib.dump(models[family],OUT/'results'/f'{family}.joblib')
    (OUT/'results'/'final_manifest.json').write_text(json.dumps(dict(frozen_selection_sha256=frozen_hash,fit_count=len(tr),calibration_count=len(ca),test_count=len(te),unseen_plate_count=int(newplate.sum())),indent=2),encoding='utf8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['development','final'],required=True); args=ap.parse_args()
    data=load_data(); (development if args.stage=='development' else final)(data)
