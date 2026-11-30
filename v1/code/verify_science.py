"""Independent numerical checks for the scientific contract.

Checks actual waveform transformations, temporal causality and held-out splits.
These validate implementation properties, not predictive accuracy or causal physics.
Run with the same environment as experiment.py. Writes audit/science_verification.json.
"""
import hashlib, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from extract_waveforms import extract_array, CHANNELS
from experiment import DS, OUT as RUN, load_data, thermal_features, design, is_amplitude, WeightModel

OUT=RUN/'audit'

def check(close, message):
    if not close: raise AssertionError(message)

def main():
    warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning)
    report={}; d=load_data()
    # Time intervals are disjoint, sorted and exhaustive; no label-matched row dropped.
    groups=[d[d.split==s] for s in ['train','validation','calibration','test']]
    check(sum(map(len,groups))==len(d) and d.ts.is_unique,'Partitions lost or duplicated events')
    check(all(a.day.max()<b.day.min() for a,b in zip(groups,groups[1:])), 'Partitions overlap in time')
    check(d.ts.is_monotonic_increasing,'Events not chronologically sorted')
    report['splits']={'status':'pass','counts':d.split.value_counts().to_dict()}

    # Deliberately corrupt/add future hourly values: earlier features must not change.
    hourly=pd.read_csv(DS/'02_标签与温度'/'temperature_monthly.csv')
    cut=pd.Timestamp(groups[1].ts.min()).floor('h')
    early=d.loc[pd.to_datetime(d.ts)<cut].copy()
    base=thermal_features(early,hourly).sort_values('ts').reset_index(drop=True)
    altered=hourly.copy(); future=pd.to_datetime(altered.hour)>=cut
    altered.loc[future,'T_plate_mean']=10000
    # Values belonging to interpolated empty hours must have no influence either.
    altered.loc[altered.n_veh.isna(),'T_plate_mean']=-10000
    extra=altered.iloc[[-1]].copy()
    extra['hour']=(max(cut,pd.to_datetime(altered.hour).max())+pd.Timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S')
    extra['T_plate_mean']=90000
    changed=thermal_features(early,pd.concat([altered,extra],ignore_index=True)).sort_values('ts').reset_index(drop=True)
    pd.testing.assert_frame_equal(base,changed)
    available=pd.to_datetime(base.available)
    check(((available<=pd.to_datetime(base.ts))|available.isna()).all(),'Thermal observation from future')
    truncated=thermal_features(early,hourly.loc[pd.to_datetime(hourly.hour)<cut]).sort_values('ts').reset_index(drop=True)
    pd.testing.assert_frame_equal(base,truncated)
    report['temperature_causality']={'status':'pass','early_events_checked':len(early),'future_perturbation_invariant':True,'future_append_invariant':True,'future_deletion_invariant':True,'interpolated_hour_values_ignored':True}

    # Verify scale and DC-offset properties on actual held-out-independent waveforms.
    labels=pd.read_csv(DS/'02_标签与温度'/'labels.csv')
    training_labels=labels[labels.ts.isin(groups[0].ts)]
    chosen=training_labels.iloc[np.linspace(0,len(training_labels)-1,min(5,len(training_labels)),dtype=int)]
    features=[]; scaled_features=[]; invariant_errors=[]; homogeneous_errors=[]
    scale=1.7
    for r in chosen.itertuples():
        raw=pd.read_csv(DS/'01_原始振动'/r.file)[CHANNELS].to_numpy(float)
        original=extract_array(raw,r.i0_local,r.i1_local)
        scaled=extract_array(scale*raw,r.i0_local,r.i1_local)
        shifted=extract_array(raw+np.array([30,-10,100,-50,5]),r.i0_local,r.i1_local)
        for key,v in original.items():
            check(np.isclose(shifted[key],v,rtol=2e-7,atol=2e-10),f'DC offset changes {key}')
            predicted=scale*v if is_amplitude(key) else v
            check(np.isclose(scaled[key],predicted,rtol=2e-7,atol=2e-10),f'Scale degree assignment wrong: {key}')
            err=abs(scaled[key]-predicted)/max(abs(predicted),1e-12)
            (homogeneous_errors if is_amplitude(key) else invariant_errors).append(err)
        features.append({'ts':r.ts,**original});scaled_features.append({'ts':r.ts,**scaled})
    orig=pd.DataFrame(features); alt=pd.DataFrame(scaled_features)
    keys=[k for k in orig if k!='ts']
    one=d[d.ts.isin(orig.ts)].copy().set_index('ts').loc[orig.ts].reset_index()
    two=one.copy();one[keys]=orig[keys].to_numpy();two[keys]=alt[keys].to_numpy()
    shapes={}
    for scope in ['sensor','assisted','typed']:
        x,a=design(one,scope,'memory',True);xx,aa=design(two,scope,'memory',True)
        check(np.allclose(x,xx,rtol=2e-7,atol=2e-8,equal_nan=True),f'Normalized shape is not invariant: {scope}')
        check(np.allclose(aa-a,np.log(scale),atol=1e-10),f'Log-amplitude wrong: {scope}')
        shapes[scope]=len(x.columns)
    report['waveform_properties']={'status':'pass','waveforms_checked':len(chosen),'positive_scale':scale,'features_checked':len(keys),'amplitude_homogeneity_max_relative_error':float(max(homogeneous_errors)),'shape_invariance_max_relative_error':float(max(invariant_errors)),'dc_offset_invariant':True,'normalized_design_dimensions':shapes}

    # End-to-end exact exponent test with a small ridge surrogate using same API.
    # The empirical selected predictor is not refitted/modified by this test.
    cfg=dict(kind='equivariant',scope='typed',temperature='memory',algorithm='ridge',alpha=100,p=.75)
    model=WeightModel(cfg).fit(d[d.split=='train'])
    p=model.predict(one);pp=model.predict(two)
    check(np.allclose(pp/p,scale**.75,rtol=2e-7,atol=2e-8),'Prediction violates stated scaling law')
    # Never permit target-bearing or entity identifiers in model design.
    forbidden=['gross_weight_t','w_t','axle_sum_t','sum_minus_gross','band','plate','ts','file']+[f'axle{i}_t' for i in range(1,9)]
    for scope in ['sensor','assisted','typed']:
        x,_=design(d,scope,'memory',True)
        check(not set(forbidden)&set(x.columns),f'Target/identifier leakage: {scope}')
        if scope=='sensor':check(not any(k.startswith('type_') or k in ['log_speed','n_axle'] or 'evt' in k for k in x),'Assisted inputs entered sensor design')
    report['model_properties']={'status':'pass','verified_exponent':.75,'observed_prediction_ratios':(pp/p).tolist(),'expected_prediction_ratio':scale**.75,'target_and_entity_features_excluded':True,'note':'The numerical law assumes inactive amplitude denominator floor and output clipping; it is not a physical law or accuracy guarantee.'}

    report['overall_status']='pass'
    report['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('experiment.py'),Path(__file__).with_name('extract_waveforms.py')]}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'science_verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
