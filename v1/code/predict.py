"""Predict supplied acceleration clips without mass/axle-weight labels.
events.csv: ts,file,T_plate_mean,T_air; assisted models additionally require
speed_kmh,n_axle,i0_local,i1_local; typed models also require axle_type.
--hourly accepts the same hourly format as training. No mass columns are needed.
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from experiment import WeightModel, thermal_features
from extract_waveforms import extract_array, CHANNELS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--events',type=Path,required=True)
    p.add_argument('--waveforms',type=Path,required=True);p.add_argument('--hourly',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();model=joblib.load(a.model);events=pd.read_csv(a.events)
    rows=[];scope=model.cfg['scope']
    for r in events.to_dict('records'):
        raw=pd.read_csv(a.waveforms/r['file'])[CHANNELS].to_numpy(float)
        if scope=='sensor':i0,i1=0,len(raw)-1
        else:i0,i1=r['i0_local'],r['i1_local']
        rows.append(dict(ts=r['ts'],**extract_array(raw,i0,i1)))
    d=events.merge(pd.DataFrame(rows),on='ts',validate='one_to_one')
    d=d.merge(thermal_features(d,pd.read_csv(a.hourly)),on='ts',validate='one_to_one')
    if scope=='typed':
        for at in ['11','12','157','115','1127','112','15','127','155','125']:
            d['type_'+at]=(d.axle_type.astype(str)==at).astype(float)
    result=d[['ts']].copy();result['predicted_weight_t']=model.predict(d)
    a.output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(a.output,index=False)
    print(f'Saved {len(result)} predictions: {a.output}')

if __name__=='__main__':main()
