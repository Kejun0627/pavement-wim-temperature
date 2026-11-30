"""Numerical and schema checks for target-free advanced feature extraction."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from advanced_features import features_from_array,CHANNELS


def main():
    root=Path(__file__).resolve().parents[2]
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',type=Path,default=root/'WIM数据集_2026-08-04'/'WIM数据集_2026-08-04')
    ap.add_argument('--features',type=Path,default=root/'v2'/'data'/'advanced_features.csv')
    args=ap.parse_args()
    index=pd.read_csv(args.dataset/'02_标签与温度'/'vib_index.csv',usecols=['ts','file','i0_local','i1_local'])
    meta=pd.read_csv(args.dataset/'02_标签与温度'/'labels.csv',usecols=['ts','speed_kmh','n_axle'])
    rows=index.merge(meta,on='ts',how='left',validate='one_to_one').sort_values('ts').reset_index(drop=True)
    frame=pd.read_csv(args.features)
    manifest=json.loads(args.features.with_suffix('.json').read_text(encoding='utf8'))
    degrees=manifest['homogeneity_degrees']
    checks=[]
    for ix in sorted({0,len(rows)//2,len(rows)-1}):
        row=rows.iloc[ix]
        raw=pd.read_csv(args.dataset/'01_原始振动'/row.file,usecols=CHANNELS)[CHANNELS].to_numpy(float)
        arguments=[row.i0_local,row.i1_local,row.speed_kmh,int(row.n_axle)]
        base,deg=features_from_array(raw,*arguments)
        for scale in [.5,2.,5.]:
            changed,_=features_from_array(raw*scale,*arguments)
            expected=np.array([base[k]*scale**deg[k] for k in base])
            actual=np.array([changed[k] for k in base])
            normalized=np.abs(actual-expected)/np.maximum(1.,np.abs(expected))
            checks.append(dict(ts=row.ts,scale=scale,max_normalized_error=float(normalized.max()),
                               passed=bool(np.allclose(actual,expected,rtol=1e-7,atol=1e-9))))
        shifted,_=features_from_array(raw+np.array([20,-10,80,-50,5])[None,:],*arguments)
        expected=np.array(list(base.values()));actual=np.array(list(shifted.values()))
        checks.append(dict(ts=row.ts,dc_offset_mV=[20,-10,80,-50,5],
            max_normalized_error=float(np.max(np.abs(actual-expected)/np.maximum(1.,np.abs(expected)))),
            passed=bool(np.allclose(actual,expected,rtol=1e-7,atol=1e-9))))
    constants=frame.drop(columns='ts').columns[frame.drop(columns='ts').nunique()<=1].tolist()
    all_finite=bool(np.isfinite(frame.drop(columns='ts').to_numpy()).all())
    schema_match=set(frame.columns)-{'ts'}==set(degrees)
    identifiers_match=set(frame.ts)==set(rows.ts) and not frame.ts.duplicated().any()
    result=dict(all_checks_pass=all(x['passed'] for x in checks) and all_finite and schema_match and identifiers_match,
        n_events=len(frame),n_features=len(degrees),finite=all_finite,schema_match=schema_match,
        identifiers_match=bool(identifiers_match),constants=constants,property_checks=checks,
        degree_counts={str(k):list(degrees.values()).count(k) for k in sorted(set(degrees.values()))},
        ringdown_valid_fraction=float(frame.p_ringdown_valid.mean()),
        ringdown_positive_fraction=float(frame.p_ringdown_positive_decay.mean()),
        ringdown_high_quality_fraction=float(((frame.p_ringdown_fit_r2>=.8)&(frame.p_ringdown_positive_decay==1)).mean()),
        selected_group_count_counts={str(k):int(v) for k,v in frame.p_selected_peak_count.value_counts().sort_index().items()},
        degree_note='Common scaling includes all noise samples; zero placeholders remain zero. Floors can invalidate the mathematical degree at extremely small amplitudes.',
        feature_csv_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest())
    destination=args.features.with_name('advanced_feature_checks.json')
    destination.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='property_checks'},ensure_ascii=False,indent=2))
    if not result['all_checks_pass']:
        print(json.dumps(checks,ensure_ascii=False,indent=2));raise SystemExit(1)


if __name__=='__main__':main()
