"""Portable CLI for larger same-contract datasets and label-free batch inference.

Examples and environment setup are in ../README_zh.txt. Saved models are trusted
local Python pickle files; never load untrusted joblib files.
"""
from pathlib import Path
import argparse,json,sys,subprocess,hashlib
import numpy as np
import pandas as pd
import joblib
from wim_data import add_context,load_dataset,validate_protocol,FORBIDDEN,consistent_join,validate_acquisition_index
from run_experiments import Estimator,metrics
HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('extract');p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p=sub.add_parser('protocol');p.add_argument('--labels',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--folds',type=int,default=3);p.add_argument('--test-days',type=int,default=7);p.add_argument('--inner-days',type=int,default=3)
    for cmd in ['validate','fit']:
        p=sub.add_parser(cmd);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--waveforms',type=Path,required=True);p.add_argument('--advanced',type=Path,required=True);p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path,required=True)
        if cmd=='validate':p.add_argument('--protocol',type=Path,required=True)
        else:p.add_argument('--config',type=Path,required=True);p.add_argument('--family',default='thermal')
    p=sub.add_parser('predict');p.add_argument('--model',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('merge');p.add_argument('--events',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--waveforms',type=Path,required=True);p.add_argument('--advanced',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.command=='extract':
        validate_acquisition_index(a.dataset)
        a.output.mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,str(HERE/'baseline_features.py'),'--dataset',str(a.dataset),'--output',str(a.output/'baseline_features.csv')],check=True)
        subprocess.run([sys.executable,str(HERE/'extract_waveforms.py'),'--dataset',str(a.dataset),'--output',str(a.output/'waveform_features.csv')],check=True)
        subprocess.run([sys.executable,str(HERE/'advanced_features.py'),'--dataset',str(a.dataset),'--output',str(a.output/'advanced_features.csv'),'--workers',str(a.workers)],check=True)
    elif a.command=='protocol':
        if min(a.folds,a.test_days,a.inner_days)<1:raise ValueError('folds and day lengths must be positive')
        d=pd.read_csv(a.labels);last=pd.to_datetime(d.ts).max().normalize();folds=[]
        for offset in reversed(range(a.folds)):
            end=last-pd.Timedelta(days=offset*a.test_days);start=end-pd.Timedelta(days=a.test_days-1);train=start-pd.Timedelta(days=1);inner=train-pd.Timedelta(days=a.inner_days)
            folds.append({k:v.strftime('%Y-%m-%d') for k,v in dict(inner_train_end=inner,inner_validation_start=inner+pd.Timedelta(days=1),train_end=train,test_start=start,test_end=end).items()})
        protocol={'design':'Expanding chronological folds; freeze before evaluation on a new dataset','outer_folds':folds,'target':'Pooled MAPE <10%','excluded_predictors':FORBIDDEN}
        counts=validate_protocol(add_context(d),protocol);protocol['partition_counts']=counts
        a.output.write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf8');print(json.dumps(counts))
    elif a.command in ['validate','fit']:
        validate_acquisition_index(a.dataset)
        d=load_dataset(a.dataset,a.advanced,a.waveforms,a.baseline)
        if a.command=='validate':
            protocol=json.loads(a.protocol.read_text(encoding='utf8'));report=dict(rows=len(d),date_min=d.date.min(),date_max=d.date.max(),folds=validate_protocol(d,protocol),missing=dict(d.isna().sum()[lambda v:v>0].astype(int)),types=dict(d.axle_type.value_counts().astype(int)))
            a.output.write_text(json.dumps(report,indent=2,default=int),encoding='utf8');print(json.dumps(report,default=int))
        else:
            cfg=json.loads(a.config.read_text(encoding='utf8'));cfg=cfg.get(a.family,cfg);model=Estimator(cfg).fit(d)
            if set(model.columns).intersection(FORBIDDEN):raise AssertionError('Target or identity entered predictor schema')
            joblib.dump(model,a.output)
            meta=dict(training_rows=len(d),training_start=d.ts.min(),training_end=d.ts.max(),config=cfg,features=model.columns,evaluation='Refit on all available rows for future inference; no held-out accuracy estimate from this fit')
            a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8');print(f'Saved model fitted on {len(d)} rows')
    elif a.command=='merge':
        d=pd.read_csv(a.events)
        for path in [a.baseline,a.waveforms,a.advanced]:
            d=consistent_join(d,pd.read_csv(path),str(path))
        d=add_context(d)
        # The event file must supply speed_kmh, n_axle, axle_type and temperatures.
        d.to_csv(a.output,index=False);print(f'Merged {len(d)} event records')
    else:
        # Compatibility with experimental snapshots created as __main__.Estimator.
        setattr(sys.modules['__main__'],'Estimator',Estimator)
        model=joblib.load(a.model);d=add_context(pd.read_csv(a.features));original=len(d)
        if d.ts.isna().any() or not d.ts.is_unique or not len(d):raise ValueError('Nonempty unique event timestamps required')
        d=d.drop(columns=[c for c in FORBIDDEN if c in d and c not in ['ts','date']],errors='ignore')
        pred=model.predict(d)
        if len(pred)!=original or not np.isfinite(pred).all():raise AssertionError('Invalid prediction output')
        out=pd.DataFrame({'ts':d.ts,'predicted_mass_t':pred});out.to_csv(a.output,index=False);print(f'Predicted {len(out)} events without reference-mass labels')

if __name__=='__main__':main()
