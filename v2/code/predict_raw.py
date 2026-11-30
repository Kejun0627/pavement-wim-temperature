"""Mass-label-free inference from raw clips using a saved main Estimator.

events.csv: ts,file,pk_col,i0_local,i1_local,speed_kmh,n_axle,axle_type,
T_plate_mean,T_air,T_plate_range. All are observations or assisted metadata.
For other sensor calibrations retrain with consistently extracted features.
"""
from pathlib import Path
import argparse,sys
import joblib
import numpy as np
import pandas as pd
from run_experiments import Estimator
from wim_data import add_context,thermal_features
from baseline_features import extract_baseline
from extract_waveforms import extract_array,CHANNELS
from advanced_features import features_from_array

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--model',type=Path,required=True);ap.add_argument('--events',type=Path,required=True);ap.add_argument('--waveforms',type=Path,required=True);ap.add_argument('--hourly',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    setattr(sys.modules['__main__'],'Estimator',Estimator);m=joblib.load(a.model)
    cols=['ts','file','pk_col','i0_local','i1_local','speed_kmh','n_axle','axle_type','T_plate_mean','T_air','T_plate_range'];events=pd.read_csv(a.events,usecols=cols);rows=[]
    if events.empty or events.ts.isna().any() or not events.ts.is_unique:raise ValueError('Nonempty unique event timestamps required')
    for r in events.to_dict('records'):
        raw=pd.read_csv(a.waveforms/r['file']);x=raw[CHANNELS].to_numpy(float)
        row=dict(r);row.update(extract_baseline(raw,r['pk_col'],r['i0_local'],r['i1_local'],r['speed_kmh'],r['n_axle']))
        row.update(extract_array(x,r['i0_local'],r['i1_local']))
        advanced,_=features_from_array(x,r['i0_local'],r['i1_local'],r['speed_kmh'],r['n_axle']);row.update(advanced);rows.append(row)
    d=add_context(pd.DataFrame(rows))
    if m.cfg.get('temperature')=='memory':
        if a.hourly is None:raise ValueError('Memory model needs --hourly causal observations')
        t=thermal_features(d,pd.read_csv(a.hourly));d=d.drop(columns=['thermal_contrast']).merge(t,on='ts',validate='one_to_one')
    pred=m.predict(d)
    if len(pred)!=len(events) or not np.isfinite(pred).all() or np.any(pred<=0):raise ValueError('Invalid predicted masses')
    out=pd.DataFrame({'ts':d.ts,'predicted_mass_t':pred});a.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.output,index=False);print(f'Predicted {len(out)} raw events without mass labels')

if __name__=='__main__':main()
