"""Verify and collect independently executed, fixed TabPFN forward folds.

No fitting or selection is performed. All declared models and rows are retained.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,shutil
import numpy as np
import pandas as pd


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root=Path(__file__).resolve().parents[2]
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=root/'v2'/'results'/'tabpfn')
    ap.add_argument('--protocol',type=Path,default=root/'v2'/'protocol.json')
    ap.add_argument('--dataset',type=Path,default=root/'WIM数据集_2026-08-04'/'WIM数据集_2026-08-04')
    args=ap.parse_args();out=args.output
    protocol=json.loads(args.protocol.read_text(encoding='utf8'))
    baseline=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    if baseline.get('collection_complete'):
        baseline=json.loads((out/'fold1_manifest_start.json').read_text(encoding='utf8'))
    predictions=[];fold_rows=[];proof=[];copies=[]
    labels=pd.read_csv(args.dataset/'02_标签与温度'/'labels.csv',usecols=['ts','gross_weight_t'])
    labels['date']=pd.to_datetime(labels.ts).dt.strftime('%Y-%m-%d')
    models=[c['name']+'_'+d for c in baseline['configs'] for d in ['median','mape_grid']]
    for fold,split in enumerate(protocol['outer_folds'],1):
        location=out if fold==1 else out/f'fold{fold}_run'
        path=location/f'fold{fold}_predictions.csv';primary=pd.read_csv(path)
        frame=primary[['fold','ts','date','gross_weight_t','axle_type','T_plate_mean']].copy()
        expected=labels.loc[labels.date.between(split['test_start'],split['test_end'])].sort_values('ts')
        if frame.ts.tolist()!=expected.ts.tolist():raise ValueError(f'Timestamp coverage/order mismatch in fold{fold}')
        if not np.array_equal(frame.gross_weight_t.to_numpy(),expected.gross_weight_t.to_numpy()):
            raise ValueError(f'Reference-label mismatch in fold{fold}')
        quantile_hashes={};source_files={};rows_list=[]
        for cfg in baseline['configs']:
            aux=out/f'fold{fold}_temperature_run'
            use_aux=(cfg['name']=='tabpfn_physics_temperature' and (aux/'manifest.json').exists())
            source=aux if use_aux else location
            manifest=baseline if source==out else json.loads((source/'manifest.json').read_text(encoding='utf8'))
            for field in ['checkpoint_sha256','source_sha256','protocol_sha256','calibrator_source_sha256',
                          'quantiles','estimators','threads','random_state','feature_columns','versions']:
                if manifest[field]!=baseline[field]:raise ValueError(f'Inconsistent {field} in fold{fold}')
            if cfg not in manifest['configs']:raise ValueError('Executed model differs from declared configuration')
            if use_aux and not manifest['complete']:raise ValueError('Auxiliary execution has not completed')
            ppath=source/f'fold{fold}_predictions.csv';part=pd.read_csv(ppath)
            if not part[['ts','date','gross_weight_t','axle_type','T_plate_mean']].equals(frame[['ts','date','gross_weight_t','axle_type','T_plate_mean']]):
                raise ValueError('Per-configuration event/reference alignment mismatch')
            readouts=[cfg['name']+'_'+decision for decision in ['median','mape_grid']]
            for name in readouts:frame[name]=part[name].to_numpy()
            source_files[str(ppath)]=sha(ppath)
            cfg_rows=pd.read_csv(source/'fold_metrics.csv')
            cfg_rows=cfg_rows.loc[(cfg_rows.fold==fold)&cfg_rows.model.isin(readouts)].copy()
            if len(cfg_rows)!=2 or set(cfg_rows.model)!=set(readouts):raise ValueError('Incomplete configuration metrics')
            rows_list.append(cfg_rows)
            qpath=source/f'fold{fold}_{cfg["name"]}_quantiles.npz'
            with np.load(qpath,allow_pickle=False) as q:
                if q['ts'].tolist()!=frame.ts.tolist():raise ValueError('Quantile timestamp mismatch')
                if not np.array_equal(q['quantile_levels'],np.array(baseline['quantiles'])):
                    raise ValueError('Quantile grid mismatch')
                z=q['log_mass_quantiles'].astype(float)
                if z.shape!=(len(frame),41) or not np.isfinite(z).all() or (np.diff(z,axis=1)<-1e-6).any():
                    raise ValueError('Invalid quantile matrix')
                mass=np.exp(z);order=np.argsort(mass,axis=1,kind='stable')
                sorted_mass=np.take_along_axis(mass,order,axis=1)
                cumulative=np.cumsum(1/sorted_mass,axis=1)
                ix=np.argmax(cumulative>=cumulative[:,-1,None]/2,axis=1)
                grid=sorted_mass[np.arange(len(frame)),ix]
                for decision,value in [('median',mass[:,20]),('mape_grid',grid)]:
                    if not np.allclose(value,frame[cfg['name']+'_'+decision],rtol=1e-10,atol=1e-12):
                        raise ValueError(f'Point prediction not reproduced from saved grid: fold{fold}, {cfg["name"]}')
            quantile_hashes[qpath.name]=sha(qpath)
            if source!=out:copies.append((qpath,out/qpath.name))
        if not np.isfinite(frame[models].to_numpy()).all() or (frame[models].to_numpy()<=0).any():
            raise ValueError(f'Invalid prediction in fold{fold}')
        rows=pd.concat(rows_list,ignore_index=True)
        if len(rows)!=len(models) or set(rows.model)!=set(models):raise ValueError('Incomplete fold metrics')
        predictions.append(frame);fold_rows.append(rows)
        proof.append(dict(fold=fold,n=len(frame),prediction_file=str(path),prediction_sha256=sha(path),
                          source_prediction_sha256=source_files,quantile_sha256=quantile_hashes,all_models_verified=True))
    pooled=pd.concat(predictions,ignore_index=True)
    if pooled.ts.duplicated().any():raise ValueError('Outer folds overlap')
    metrics=[];y=pooled.gross_weight_t.to_numpy()
    for model in models:
        p=pooled[model].to_numpy();ape=100*np.abs(p-y)/y
        metrics.append(dict(model=model,n=len(y),MAPE=float(ape.mean()),MAE=float(np.abs(p-y).mean()),
            RMSE=float(np.sqrt(np.mean((p-y)**2))),R2=float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)),
            within10=float(100*np.mean(ape<=10)),medianAPE=float(np.median(ape))))
    (out/'fold1_manifest_start.json').write_text(json.dumps(baseline,indent=2,ensure_ascii=False),encoding='utf8')
    for source,destination in copies:shutil.copyfile(source,destination)
    for frame in predictions:frame.to_csv(out/f'fold{int(frame.fold.iloc[0])}_predictions.csv',index=False)
    pd.concat(fold_rows,ignore_index=True).to_csv(out/'fold_metrics.csv',index=False)
    pooled.to_csv(out/'pooled_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'pooled_metrics.csv',index=False)
    manifest=dict(baseline,complete=True,collection_complete=True,n_evaluated=len(pooled),
        folds=list(range(1,len(proof)+1)),parallel_execution=True,
        fold1_execution_note='Initial process interrupted after all five fold1 configurations were persisted; each complete quantile grid and point output independently verified.',
        scheduling_note='The final fold3 physics-temperature configuration was scheduled independently using freed CPU capacity, with identical context and settings; original fold3 worker stopped after its first four completed configurations.',
        collector_source_sha256=sha(__file__),collected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        verification=proof,predictions_sha256=sha(out/'pooled_predictions.csv'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__=='__main__':main()
