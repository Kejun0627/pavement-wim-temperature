"""Configurable forward nested validation for temperature-aware mass estimation.
All labels stay local. Original data and previous experiments are never overwritten.
"""
from pathlib import Path
import os,sys,json,argparse,time,hashlib,warnings
os.environ.setdefault('OMP_NUM_THREADS','3')
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
import joblib
ROOT=Path(__file__).resolve().parents[2]
from wim_data import thermal_features,BASE,THERM,load_dataset,validate_protocol
warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning)
DEFAULT_DS=ROOT/'WIM数据集_2026-08-04'/'WIM数据集_2026-08-04'
OUT=ROOT/'v2'
def amplitude_column(c):
    return c in ['imp_v','imp_env','imp_per_axle','v_peak','mean_amp','P_west'] or (c.startswith('p_') and c.endswith(('_rms','_area','_peak','_rms_total','_square_integral')))

def load_data(dataset=DEFAULT_DS,advanced=None,waveforms=None,baseline=None):
    return load_dataset(dataset,advanced,waveforms or OUT/'data'/'waveform_features.csv',baseline)

def metrics(y,p):
    ape=np.abs(p-y)/y*100
    return dict(n=len(y),MAPE=float(ape.mean()),MAE=float(np.abs(p-y).mean()),RMSE=float(np.sqrt(np.mean((p-y)**2))),R2=float(r2_score(y,p)),within10=float((ape<=10).mean()*100),medianAPE=float(np.median(ape)))

class Estimator:
    def __init__(self,cfg):self.cfg=cfg
    def features(self,d):
        cols=BASE+[c for c in d if c.startswith('type_')]
        if self.cfg['features'] in ['spatial','advanced']:
            cols += [c for c in d if c.startswith('w_evt_') and any(s in c for s in ['share','spatial','fraction','spectral','corr'])]
        if self.cfg['features']=='advanced':cols += [c for c in d if c.startswith('p_')]
        if self.cfg['temperature']=='instant':cols+=['T_plate_mean','T_air','thermal_contrast','T_plate_range']
        elif self.cfg['temperature']=='memory':cols+=THERM+['T_plate_range']
        x=d[list(dict.fromkeys(cols))].copy()
        if getattr(self,'calibrator',None) is not None:
            corrected=self.calibrator.transform(d)
            for c in corrected:
                if c in x:x[c]=corrected[c]
        for c in x:
            if amplitude_column(c):
                x[c]=np.log(np.maximum(x[c],1e-15))
        return x.replace([np.inf,-np.inf],np.nan)
    def build(self):
        c=self.cfg;alg=c.get('algorithm','cat')
        if alg=='extra':return ExtraTreesRegressor(n_estimators=350,min_samples_leaf=3,max_features=.7,n_jobs=3,random_state=43)
        if alg=='svr':return SVR(C=c.get('C',10),epsilon=.08,gamma='scale')
        if alg=='lgbm':
            from lightgbm import LGBMRegressor
            return LGBMRegressor(n_estimators=600,learning_rate=.025,num_leaves=15,min_child_samples=25,reg_lambda=5,objective='regression_l1' if c['loss']!='logRMSE' else 'regression',verbosity=-1,n_jobs=3,random_state=43)
        return CatBoostRegressor(iterations=c.get('iterations',650),depth=c.get('depth',5),learning_rate=.035,l2_leaf_reg=8,loss_function='RMSE' if c['loss']=='logRMSE' else 'MAE',thread_count=3,verbose=False,random_seed=43,allow_writing_files=False)
    def fit(self,d):
        self.calibrator=None;x=self.features(d)
        if self.cfg.get('calibration',0)>0:
            from thermal_calibration import ThermalCalibrator
            amp=[c for c in x if amplitude_column(c)]
            self.calibrator=ThermalCalibrator(amplitude_columns=amp,strength=self.cfg['calibration'],thermal_mode='instant')
            corrected=self.calibrator.fit_transform(d,d.gross_weight_t.to_numpy(),groups=d.date.to_numpy())
            for c in corrected:
                if c in x:x[c]=np.log(np.maximum(corrected[c],1e-15))
        self.columns=list(x);self.imp=SimpleImputer(strategy='median');v=self.imp.fit_transform(x)
        self.scaler=StandardScaler().fit(v);v=self.scaler.transform(v)
        self.keep=np.arange(v.shape[1]);k=self.cfg.get('topk',0)
        if k and k<v.shape[1]:
            mi=mutual_info_regression(v,np.log(d.gross_weight_t),random_state=43);self.keep=np.argsort(mi)[-k:]
        v=v[:,self.keep];y=d.gross_weight_t.to_numpy(float);target=y if self.cfg['loss']=='mape' else np.log(y);weights=1/y if self.cfg['loss']=='mape' else None
        self.model=self.build();kw={} if weights is None or self.cfg.get('algorithm')=='extra' else {'sample_weight':weights}
        self.model.fit(v,target,**kw);self.experts={}
        if self.cfg.get('route',False):
            for r in [0,1,2]:
                m=d.route.to_numpy()==r
                if m.sum()>=80:
                    ex=self.build();ex.fit(v[m],target[m],**({} if weights is None else {'sample_weight':weights[m]}));self.experts[r]=ex
        return self
    def predict(self,d):
        x=self.features(d);v=self.scaler.transform(self.imp.transform(x[self.columns]))[:,self.keep];p=self.model.predict(v)
        for r,m in self.experts.items():
            mask=d.route.to_numpy()==r
            if mask.any():p[mask]=m.predict(v[mask])
        return np.maximum(p,.1) if self.cfg['loss']=='mape' else np.exp(np.clip(p,-10,10))

def configs():
    c=[]
    for features in ['base','advanced']:
        for loss in ['logMAE','mape','logRMSE']:
            for route in [False,True]:
                c.append(dict(name=f'{features}_{loss}_r{int(route)}',family=features,features=features,loss=loss,route=route,temperature='instant',depth=5,calibration=0))
    c += [dict(name=f'advanced_{alg}',family='advanced',features='advanced',loss='logMAE',route=False,temperature='instant',algorithm=alg) for alg in ['extra','lgbm','svr']]
    for strength in [.5,1]:
        for route in [False,True]:
            c.append(dict(name=f'thermal_{strength}_r{int(route)}',family='thermal',features='advanced',loss='logMAE',route=route,temperature='instant',depth=5,calibration=strength))
    # Capacity-sensitive feature selection is fitted within each training partition.
    c += [dict(name=f'advanced_top{k}',family='advanced',features='advanced',loss='logMAE',route=False,temperature='instant',depth=4,topk=k) for k in [32,64]]
    return c

def run_selection(tr,va,candidates,outfile):
    rows=[]
    for c in candidates:
        start=time.time();model=Estimator(c).fit(tr);r=dict(name=c['name'],family=c['family'],**metrics(va.gross_weight_t.to_numpy(),model.predict(va)),seconds=time.time()-start);rows.append(r)
        pd.DataFrame(rows).to_csv(outfile,index=False);print(r,flush=True)
    winners={}
    for fam in sorted(set(c['family'] for c in candidates)):
        n=min([r for r in rows if r['family']==fam],key=lambda r:r['MAPE'])['name'];winners[fam]=next(c for c in candidates if c['name']==n)
    return winners

def evaluate(d,chosen,train_end,test_start,test_end,tag,out):
    tr=d[d.date<=train_end];te=d[d.date.between(test_start,test_end)];rows=[];p=te[['ts','date','gross_weight_t','axle_type','T_plate_mean']].copy()
    variants=dict(chosen)
    # Fixed-config temperature interventions do not select by outer test.
    if 'thermal' in chosen:
        variants['thermal_no_correction']=dict(chosen['thermal'],calibration=0)
        variants['thermal_no_temperature']=dict(chosen['thermal'],calibration=0,temperature='none')
    for name,c in variants.items():
        m=Estimator(c).fit(tr);pr=m.predict(te);p[name]=pr;rows.append(dict(fold=tag,model=name,**metrics(te.gross_weight_t.to_numpy(),pr)))
        joblib.dump(m,out/f'{tag}_{name}.joblib')
    p.to_csv(out/f'{tag}_predictions.csv',index=False);pd.DataFrame(rows).to_csv(out/f'{tag}_metrics.csv',index=False)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,default=DEFAULT_DS);ap.add_argument('--advanced',type=Path,default=OUT/'data'/'advanced_features.csv');ap.add_argument('--waveforms',type=Path);ap.add_argument('--baseline',type=Path);ap.add_argument('--output',type=Path,default=OUT/'results');ap.add_argument('--stage',choices=['develop','nested'],required=True);ap.add_argument('--fold',type=int);ap.add_argument('--protocol',type=Path,default=OUT/'protocol.json');args=ap.parse_args()
    args.output.mkdir(exist_ok=True,parents=True);d=load_data(args.dataset,args.advanced,args.waveforms,args.baseline);protocol=json.loads(args.protocol.read_text(encoding='utf8'));candidates=configs()
    (args.output/'candidate_grid.json').write_text(json.dumps(candidates,indent=2),encoding='utf8')
    if args.stage=='develop':
        p=protocol['development'];tr=d[d.date<=p['train_end']];va=d[d.date.between(p['validation_start'],p['validation_end'])]
        selected=run_selection(tr,va,candidates,args.output/'development_scores.csv');(args.output/'development_selected.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    else:
        validate_protocol(d,protocol)
        allrows=[]
        for i,f in enumerate(protocol['outer_folds'],1):
            if args.fold is not None and args.fold!=i:continue
            tr=d[d.date<=f['inner_train_end']];va=d[d.date.between(f['inner_validation_start'],f['train_end'])]
            selected=run_selection(tr,va,candidates,args.output/f'fold{i}_inner_scores.csv')
            (args.output/f'fold{i}_selected.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
            allrows+=evaluate(d,selected,f['train_end'],f['test_start'],f['test_end'],f'fold{i}',args.output)
        if not all((args.output/f'fold{i}_metrics.csv').exists() for i in range(1,len(protocol['outer_folds'])+1)):return
        allrows=pd.concat([pd.read_csv(args.output/f'fold{i}_metrics.csv') for i in range(1,len(protocol['outer_folds'])+1)])
        allrows.to_csv(args.output/'nested_metrics.csv',index=False)
        allp=pd.concat([pd.read_csv(args.output/f'fold{i}_predictions.csv') for i in range(1,len(protocol['outer_folds'])+1)])
        pooled=[]
        for c in ['base','advanced','thermal','thermal_no_correction','thermal_no_temperature']:pooled.append(dict(model=c,**metrics(allp.gross_weight_t.to_numpy(),allp[c].to_numpy())))
        pd.DataFrame(pooled).to_csv(args.output/'pooled_metrics.csv',index=False);allp.to_csv(args.output/'pooled_predictions.csv',index=False)

if __name__=='__main__':main()
