"""Shared, strict input contract for present and future assisted WIM datasets.

No sample-count or calendar-month assumptions. Every event key must match each
feature source exactly; stale caches cause an error instead of silent row loss.
The five-channel input contract and sensor calibration still require validation
when transferring this pipeline to another site or acquisition system.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE=['imp_v','imp_env','imp_per_axle','v_peak','dur_ms','axpk_gap','axpk_n','fwhm','mean_amp','sb4','ent_n','P_west','v_kmh','n_axle']
THERM=['T_plate_mean','T_air','thermal_contrast','thermal_delta6','thermal_age','thermal_missing']
TYPE_CODES=[11,12,157,115,1127,112,15,127,155,125]
FORBIDDEN=['gross_weight_t','plate','band','axle1_t','axle2_t','axle3_t','axle4_t','axle5_t','axle6_t','axle_sum_t','sum_minus_gross','ts','date']

def thermal_features(events,hourly):
    observed=hourly.loc[hourly.n_veh.notna() & (hourly.n_veh>0),['hour','T_plate_mean']].copy()
    observed['available']=pd.to_datetime(observed.hour)+pd.Timedelta(hours=1)
    observed=observed.sort_values('available')
    if observed.available.duplicated().any():raise ValueError('Hourly temperature keys must be unique')
    mem=[];state=None;last=None
    for row in observed.itertuples():
        if state is None:state=float(row.T_plate_mean)
        else:
            dt=(row.available-last).total_seconds()/3600
            a=np.exp(-dt/6);state=a*state+(1-a)*float(row.T_plate_mean)
        mem.append(state);last=row.available
    observed['memory6']=pd.Series(mem,index=observed.index,dtype=float)
    e=events[['ts','T_plate_mean','T_air']].copy();e['timestamp']=pd.to_datetime(e.ts)
    joined=pd.merge_asof(e.sort_values('timestamp'),observed[['available','memory6']],left_on='timestamp',right_on='available',direction='backward')
    joined['thermal_contrast']=joined.T_plate_mean-joined.T_air
    joined['thermal_delta6']=joined.T_plate_mean-joined.memory6
    joined['thermal_age']=(joined.timestamp-joined.available).dt.total_seconds()/3600
    joined['thermal_missing']=joined.memory6.isna().astype(float)
    return joined[['ts','thermal_contrast','thermal_delta6','thermal_age','thermal_missing','available']]

def strict_join(events,features,source):
    if 'ts' not in events or events.ts.isna().any() or not events.ts.is_unique:
        raise ValueError(f'{source}: left event keys must be unique and nonmissing')
    if 'ts' not in features or features.ts.isna().any() or not features.ts.is_unique:
        raise ValueError(f'{source}: unique nonmissing ts keys required')
    left,right=set(events.ts),set(features.ts)
    if left!=right:raise ValueError(f'{source}: event keys differ: {len(left-right)} missing, {len(right-left)} extra; regenerate caches for this dataset')
    overlap=set(events).intersection(features)-{'ts'}
    if overlap:raise ValueError(f'{source}: duplicate columns: {sorted(overlap)}')
    return events.merge(features,on='ts',how='left',validate='one_to_one')

def consistent_join(events,features,source):
    """Allow shared metadata only when its values agree; never prefer stale data."""
    aligned=strict_join(events[['ts']],features,source)
    shared=(set(events)&set(features))-{'ts'}
    for col in sorted(shared):
        left=events[col].reset_index(drop=True);right=aligned[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            same=np.isclose(left.to_numpy(float),right.to_numpy(float),rtol=1e-10,atol=1e-12,equal_nan=True)
        else:same=(left.eq(right)|(left.isna()&right.isna())).to_numpy()
        if not np.all(same):raise ValueError(f'{source}: conflicting shared column {col}; regenerate caches or correct metadata')
    return strict_join(events,aligned.drop(columns=list(shared)),source)

def validate_acquisition_index(dataset):
    """Legacy and multichannel extractors must describe the same raw event."""
    folder=Path(dataset)/'02_标签与温度';cols=['ts','file','i0_local','i1_local']
    labels=pd.read_csv(folder/'labels.csv',usecols=cols);index=pd.read_csv(folder/'vib_index.csv',usecols=cols)
    consistent_join(labels,index,'vib_index versus labels acquisition metadata')
    return len(labels)

def add_context(d):
    d=d.copy();d['date']=pd.to_datetime(d.ts).dt.strftime('%Y-%m-%d')
    d['route']=np.select([d.axle_type==11,d.axle_type==12],[0,1],default=2)
    for t in TYPE_CODES:d[f'type_{t}']=(d.axle_type==t).astype(float)
    if 'thermal_contrast' not in d and {'T_plate_mean','T_air'}.issubset(d):d['thermal_contrast']=d.T_plate_mean-d.T_air
    return d

def load_dataset(dataset,advanced,waveforms,baseline=None):
    dataset=Path(dataset)
    validate_acquisition_index(dataset)
    d=pd.read_csv(dataset/'02_标签与温度'/'labels.csv')
    if d.ts.isna().any() or not d.ts.is_unique:raise ValueError('labels.csv: unique nonmissing ts required; use a unique event key for simultaneous records')
    f=pd.read_csv(baseline or dataset/'04_特征值'/'features.csv')
    e=pd.read_csv(dataset/'02_标签与温度'/'environment.csv')
    d=consistent_join(d,f[['ts']+BASE],'baseline features')
    d=strict_join(d,e[['ts','T_plate_mean','T_air','T_plate_range']],'event temperature')
    d=strict_join(d,thermal_features(d,pd.read_csv(dataset/'02_标签与温度'/'temperature_monthly.csv')),'thermal history')
    d=strict_join(d,pd.read_csv(waveforms),'multichannel waveform features')
    if advanced is not None:d=strict_join(d,pd.read_csv(advanced),'advanced waveform features')
    d=add_context(d.sort_values('ts').reset_index(drop=True))
    if not (np.isfinite(d.gross_weight_t)&(d.gross_weight_t>0)).all():raise ValueError('MAPE requires finite positive reference masses')
    return d

def validate_protocol(d,protocol):
    if not protocol.get('outer_folds'):raise ValueError('At least one outer fold is required')
    previous_end=None;counts=[]
    for k,f in enumerate(protocol['outer_folds'],1):
        it,iv,te,os,oe=[pd.Timestamp(f[s]) for s in ['inner_train_end','inner_validation_start','train_end','test_start','test_end']]
        if not it<iv<=te<os<=oe:raise ValueError(f'Fold{k}: chronological partition boundaries invalid')
        if previous_end is not None and os<=previous_end:raise ValueError('Outer test intervals must not overlap')
        dates=pd.to_datetime(d.date)
        n=[int((dates<=it).sum()),int(dates.between(iv,te).sum()),int((dates<=te).sum()),int(dates.between(os,oe).sum())]
        if min(n)==0:raise ValueError(f'Fold{k}: empty partition: {n}')
        counts.append(dict(fold=k,inner_train=n[0],inner_validation=n[1],outer_train=n[2],outer_test=n[3]))
        previous_end=oe
    return counts
