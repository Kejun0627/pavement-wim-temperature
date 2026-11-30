"""Predict prepared feature rows with any delivered model, without mass labels.
Input columns must match the documented model representation. Temperature memory
must already have been constructed causally. No imputer is refitted here.
"""
import argparse
import joblib
import pandas as pd
from experiment import WeightModel
from compact_baselines import CompactModel
from compact_physics import CompactPhysics

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True);ap.add_argument('--features',required=True);ap.add_argument('--output',required=True)
    a=ap.parse_args();m=joblib.load(a.model);d=pd.read_csv(a.features)
    needed=getattr(m,'columns',[])
    if any(k.startswith('type_') for k in needed):
        for k in needed:
            if k.startswith('type_') and k not in d:d[k]=(d.axle_type.astype(str)==k[5:]).astype(float)
    result=pd.DataFrame({'predicted_weight_t':m.predict(d)})
    if 'ts' in d:result.insert(0,'ts',d.ts)
    result.to_csv(a.output,index=False)
    print(f'Predicted {len(result)} events without refitting')

if __name__=='__main__':main()
