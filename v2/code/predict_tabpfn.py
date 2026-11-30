"""Local, label-free inference for the fixed physics+temperature TabPFN role.

build-context stores all available labeled training observations for future use;
it does not generate backtest predictions. predict accepts only observed inputs.
"""
from pathlib import Path
import argparse,hashlib,json,platform
import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNRegressor
from run_tabpfn import (ROOT,DEFAULT_DS,BASE,TYPE_COLUMNS,TEMPERATURE_COLUMNS,
    PHYSICS_COLUMNS,CONFIGS,QUANTILES,block_network,feature_frame,covariates,
    decision_from_log_quantiles,load_data,sha256)
from wim_data import add_context

CFG=next(c.copy() for c in CONFIGS if c['name']=='tabpfn_physics_temperature')
RAW_EVENT_COLUMNS=['ts','file','pk_col','i0_local','i1_local','speed_kmh',
                   'n_axle','axle_type','T_plate_mean','T_air','T_plate_range']


def write_context(data,checkpoint,destination,purpose='future_deployment'):
    if not 2<=len(data)<=10000:
        raise ValueError('TabPFN v2 context must contain 2..10000 observations; no silent subsampling')
    x=feature_frame(covariates(data),CFG)
    y=np.log(data.gross_weight_t.to_numpy(float))
    if not np.isfinite(y).all():raise ValueError('Context masses must be positive and finite')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,features=x.to_numpy(float),log_mass=y,
                        feature_names=np.array(x.columns,dtype=str))
    metadata=dict(version='1.0.0',purpose=purpose,configuration=CFG,n_context=len(x),
        n_features=x.shape[1],feature_names=list(x),checkpoint_sha256=sha256(checkpoint),
        context_sha256=sha256(destination),source_sha256=sha256(__file__),
        experiment_source_sha256=sha256(Path(__file__).with_name('run_tabpfn.py')),
        estimators=2,random_state=43,quantiles=QUANTILES,fit_mode='fit_preprocessors',
        training_date_start=str(data.date.min()),training_date_end=str(data.date.max()),
        target_transform='natural logarithm of mass in tonnes',
        legacy_feature_transform='natural logarithm of six legacy magnitudes, floor1e-15',
        context_limit=10000,network_disabled=True,
        evaluation_note='Full-data deployment context must never be used to recreate the reported held-out scores.')
    destination.with_suffix('.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf8')
    return metadata


def prepare_features_csv(path):
    allowed=set(BASE+TYPE_COLUMNS+PHYSICS_COLUMNS+TEMPERATURE_COLUMNS+['ts','axle_type'])
    data=pd.read_csv(path,usecols=lambda name:name in allowed)
    if not set(TYPE_COLUMNS).issubset(data):
        if 'axle_type' not in data:raise ValueError('Prepared inputs need axle_type or all ten type indicators')
        for name in TYPE_COLUMNS:data[name]=(data.axle_type==int(name.split('_')[1])).astype(float)
    if 'thermal_contrast' not in data and {'T_plate_mean','T_air'}.issubset(data):
        data['thermal_contrast']=data.T_plate_mean-data.T_air
    return data


def prepare_raw_events(events_path,waveform_directory):
    from baseline_features import extract_baseline
    from extract_waveforms import extract_array,CHANNELS
    from advanced_features import features_from_array
    events=pd.read_csv(events_path,usecols=RAW_EVENT_COLUMNS)
    if events.ts.isna().any() or not events.ts.is_unique:
        raise ValueError('Raw events need unique nonmissing timestamp keys')
    rows=[]
    for event in events.to_dict('records'):
        if event['pk_col'] not in CHANNELS:raise ValueError('pk_col must identify one of the five observed acceleration channels')
        raw=pd.read_csv(Path(waveform_directory)/event['file'])
        x=raw[CHANNELS].to_numpy(float);row=dict(event)
        row.update(extract_baseline(raw,event['pk_col'],event['i0_local'],event['i1_local'],event['speed_kmh'],event['n_axle']))
        row.update(extract_array(x,event['i0_local'],event['i1_local']))
        physics,_=features_from_array(x,event['i0_local'],event['i1_local'],event['speed_kmh'],event['n_axle'])
        row.update(physics);rows.append(row)
    return add_context(pd.DataFrame(rows))


def predict_context(context_path,checkpoint,data,threads=2):
    block_network();torch.set_num_threads(threads)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass  # Already initialized by the local validation caller.
    context_path=Path(context_path);checkpoint=Path(checkpoint)
    metadata=json.loads(context_path.with_suffix('.json').read_text(encoding='utf8'))
    if metadata['checkpoint_sha256']!=sha256(checkpoint):raise ValueError('Checkpoint hash differs from context contract')
    if metadata['context_sha256']!=sha256(context_path):raise ValueError('Context checksum mismatch')
    if metadata['configuration']!=CFG:raise ValueError('Context is not the declared physics-temperature model')
    with np.load(context_path,allow_pickle=False) as stored:
        columns=stored['feature_names'].tolist();x=stored['features'];y=stored['log_mass']
    if not 2<=len(y)<=10000 or x.shape!=(len(y),len(columns)):
        raise ValueError('Invalid context shape or exceeded10000-row limit')
    if columns!=metadata['feature_names'] or not np.isfinite(y).all():raise ValueError('Invalid context schema/target')
    x_test=feature_frame(data,CFG)
    if list(x_test)!=columns:raise ValueError('Inference feature schema differs from context schema')
    model=TabPFNRegressor(model_path=checkpoint,device='cpu',n_estimators=metadata['estimators'],
        n_jobs=1,random_state=metadata['random_state'],ignore_pretraining_limits=False,
        inference_precision=torch.float32,fit_mode=metadata['fit_mode'])
    model.fit(pd.DataFrame(x,columns=columns),y)
    z=np.column_stack(model.predict(x_test,output_type='quantiles',quantiles=metadata['quantiles']))
    median,grid,_=decision_from_log_quantiles(z)
    out=pd.DataFrame({'prediction_median_t':median,'prediction_mape_grid_t':grid})
    if 'ts' in data:out.insert(0,'ts',data.ts.to_numpy())
    else:out.insert(0,'row',np.arange(len(data)))
    return out,z,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    build=commands.add_parser('build-context')
    build.add_argument('--dataset',type=Path,default=DEFAULT_DS)
    build.add_argument('--advanced',type=Path,default=ROOT/'v2'/'data'/'advanced_features.csv')
    build.add_argument('--waveforms',type=Path,default=ROOT/'v2'/'data'/'waveform_features.csv')
    build.add_argument('--baseline',type=Path,help='Regenerated baseline feature CSV')
    build.add_argument('--output',type=Path,default=ROOT/'v2'/'models'/'tabpfn_physics_temperature_context.npz')
    predict=commands.add_parser('predict')
    predict.add_argument('--context',type=Path,default=ROOT/'v2'/'models'/'tabpfn_physics_temperature_context.npz')
    inputs=predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--features',type=Path,help='CSV of named observed features before the six legacy log transforms')
    inputs.add_argument('--events',type=Path,help='CSV containing the raw observed/assisted event contract')
    predict.add_argument('--raw-waveforms',type=Path)
    predict.add_argument('--output',type=Path,required=True)
    predict.add_argument('--quantiles-output',type=Path)
    predict.add_argument('--threads',type=int,default=2)
    for subparser in [build,predict]:
        subparser.add_argument('--checkpoint',type=Path,default=ROOT/'v2'/'models'/'tabpfn-v2-regressor-v2_default.ckpt')
    args=parser.parse_args()
    if not args.checkpoint.is_file():raise FileNotFoundError('Local checkpoint is required; automatic downloads are disabled')
    block_network()
    if args.command=='build-context':
        data=load_data(args.dataset,advanced=args.advanced,waveforms=args.waveforms,baseline=args.baseline)
        metadata=write_context(data,args.checkpoint,args.output)
        print(json.dumps({'context':str(args.output),'n_context':metadata['n_context'],'n_features':metadata['n_features']}))
        return
    if args.threads<1:parser.error('--threads must be positive')
    if args.events is not None and args.raw_waveforms is None:parser.error('--events needs --raw-waveforms')
    data=prepare_features_csv(args.features) if args.features is not None else prepare_raw_events(args.events,args.raw_waveforms)
    if len(data)==0:raise ValueError('No inference events supplied')
    out,z,metadata=predict_context(args.context,args.checkpoint,data,args.threads)
    args.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(args.output,index=False)
    if args.quantiles_output:
        args.quantiles_output.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.quantiles_output,quantile_levels=np.array(QUANTILES),log_mass_quantiles=z)
    args.output.with_suffix('.json').write_text(json.dumps(dict(n_predictions=len(out),
        context_sha256=metadata['context_sha256'],checkpoint_sha256=metadata['checkpoint_sha256'],
        reference_mass_read=False,network_disabled=True,predictions_sha256=sha256(args.output),
        decision_note='MAPE-grid prediction minimizes only the fixed fitted41-point surrogate risk'),indent=2),encoding='utf8')
    print(f'Predicted {len(out)} events locally without reference mass labels: {args.output}')


if __name__=='__main__':main()
