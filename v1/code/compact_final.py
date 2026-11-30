"""One-time frozen compact comparator final evaluation.

Execute only after all development configuration files are frozen:
    python compact_final.py --run
This script never selects by calibration/test outcomes. It refuses to overwrite
an existing final manifest; delete nothing automatically.
"""
from pathlib import Path
import argparse, hashlib, json, os
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
import joblib
from compact_baselines import CompactModel, OUT
from experiment import load_data, metrics, unseen_plate_mask

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true',required=True);ap.parse_args()
    manifest=OUT/'compact_final_manifest.json'
    if manifest.exists():raise RuntimeError('Final evaluation already exists; refusing to overwrite frozen evidence')
    frozen=OUT/'compact_config.json'; configs=json.loads(frozen.read_text(encoding='utf-8'))
    frozen_hash=hashlib.sha256(frozen.read_bytes()).hexdigest()
    d=load_data();tr=d[d.split.isin(['train','validation'])];ca=d[d.split=='calibration'];te=d[d.split=='test']
    unseen=unseen_plate_mask(tr,te)
    preds=te[['ts','day','gross_weight_t','T_plate_mean','axle_type']].copy()
    calpreds=ca[['ts','gross_weight_t']].copy()
    rows=[];subsets=[];intervals={}
    for temp in ['none','instant','memory']:
        cfg=configs['selected'][temp]['config'];name=cfg['family']
        m=CompactModel(cfg).fit(tr);p=m.predict(te);pc=m.predict(ca)
        row={'model':name,**metrics(te.gross_weight_t.to_numpy(float),p)};rows.append(row)
        preds[name]=p;calpreds[name]=pc
        masks=[('unseen_plate',unseen),('cold_lt20',te.T_plate_mean<20),('warm_ge28',te.T_plate_mean>=28)]
        bands=np.digitize(te.gross_weight_t,[2,4,8,15,25])
        masks += [(f'mass_band_{i}',bands==i) for i in range(6)]
        for subset,mask in masks:
            if np.sum(mask)>1:
                subsets.append({'model':name,'subset':subset,**metrics(te.gross_weight_t[mask].to_numpy(float),p[np.asarray(mask)])})
        errors=np.abs(np.log(ca.gross_weight_t.to_numpy(float))-np.log(pc))
        rank=int(np.ceil((len(errors)+1)*.9));q=float(np.sort(errors)[min(rank,len(errors))-1])
        lo=p*np.exp(-q);hi=p*np.exp(q)
        preds[name+'_lo90']=lo;preds[name+'_hi90']=hi
        intervals[name]={'q':q,'n_calibration':len(ca),'coverage':float(np.mean((te.gross_weight_t>=lo)&(te.gross_weight_t<=hi))*100),'mean_width_t':float(np.mean(hi-lo)),'exchangeability_guarantee_applicable_to_time_shift':False}
        if temp=='memory':joblib.dump(m,OUT/'compact_memory.joblib')
        print(f"TEST {name}: MAPE={row['MAPE']:.6f}%",flush=True)
    pd.DataFrame(rows).to_csv(OUT/'compact_test_metrics.csv',index=False)
    preds.to_csv(OUT/'compact_test_predictions.csv',index=False)
    calpreds.to_csv(OUT/'compact_calibration_predictions.csv',index=False)
    pd.DataFrame(subsets).to_csv(OUT/'compact_test_subgroups.csv',index=False)
    (OUT/'compact_intervals.json').write_text(json.dumps(intervals,indent=2),encoding='utf-8')
    final={'frozen_compact_config_sha256':frozen_hash,'fit_count':len(tr),'calibration_count':len(ca),'test_count':len(te),'unseen_plate_count':int(unseen.sum()),'selection_on_test':False,'thermal_settings_independently_selected':True,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('compact_baselines.py')]}}
    manifest.write_text(json.dumps(final,indent=2),encoding='utf-8')

if __name__=='__main__':main()
