"""Compact variant of the same equivariant architecture, chosen before testing.
Keeps 14 established descriptors, normalized amplitude descriptors, multichannel
spatial/spectral summaries, type priors and causal temperature. No test tuning.
"""
import argparse,json,os
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from experiment import OUT,BASE,THERM,load_data,metrics,bootstrap_by_day,unseen_plate_mask
AMP=['imp_v','imp_env','imp_per_axle','v_peak','mean_amp','P_west']
SPATIAL=['w_evt_share'+str(i) for i in range(11,16)]+['w_evt_spatial_entropy','w_evt_spatial_centroid','w_evt_spatial_width','w_evt_spectral_centroid_hz','w_evt_spectral_entropy']+['w_evt_band'+b+'_fraction' for b in ['0_20','20_40','40_80','80_150','150_300','300_501']]

class CompactPhysics:
    def __init__(self,cfg):self.cfg=cfg
    def matrix(self,d):
        A=np.maximum(d.w_evt_env_area_l2.to_numpy(float),1e-15);x=d[BASE+SPATIAL].copy()
        for c in AMP:x[c]=np.log(np.maximum(d[c].to_numpy(float)/A,1e-15))
        for c in d:
            if c.startswith('type_'):x[c]=d[c]
        temp=self.cfg.get('temperature','memory')
        if temp!='none':
            for c in (THERM if temp=='memory' else THERM[:3]):x[c]=d[c]
        return x,np.log(A)
    def fit(self,d):
        x,a=self.matrix(d);self.columns=list(x);self.imp=SimpleImputer(strategy='median');x=self.imp.fit_transform(x)
        self.model=CatBoostRegressor(iterations=700,depth=5,learning_rate=.035,l2_leaf_reg=5,loss_function=self.cfg['loss'],random_seed=42,thread_count=2,verbose=False,allow_writing_files=False).fit(x,np.log(d.gross_weight_t)-self.cfg['p']*a)
        return self
    def predict(self,d):
        x,a=self.matrix(d);return np.exp(np.clip(self.model.predict(self.imp.transform(x[self.columns]))+self.cfg['p']*a,-10,10))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['development','final'],required=True);args=ap.parse_args();d=load_data()
    if args.stage=='development':
        tr=d[d.split=='train'];va=d[d.split=='validation'];rows=[];configs=[]
        for loss in ['RMSE','MAE']:
            for p in [.25,.5,.75,1,1.25]:
                cfg=dict(p=p,loss=loss,temperature='memory');m=CompactPhysics(cfg).fit(tr);r=dict(**cfg,**metrics(va.gross_weight_t.to_numpy(),m.predict(va)));rows.append(r);configs.append(cfg)
                print(r,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'results'/'compact_physics_validation.csv',index=False)
        selected=configs[int(np.argmin([r['MAPE'] for r in rows]))]
        (OUT/'results'/'compact_physics_frozen.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    else:
        cfg=json.loads((OUT/'results'/'compact_physics_frozen.json').read_text());tr=d[d.split.isin(['train','validation'])];ca=d[d.split=='calibration'];te=d[d.split=='test'];rows=[];preds=te[['ts','day','gross_weight_t']].copy();subsets=[];intervals={}
        for t in ['none','instant','memory']:
            c=dict(cfg,temperature=t);m=CompactPhysics(c).fit(tr);p=m.predict(te);pc=m.predict(ca);name='compact_physics_'+t
            rows.append(dict(model=name,**metrics(te.gross_weight_t.to_numpy(),p)));preds[name]=p
            masks=[('unseen_plate',unseen_plate_mask(tr,te))]+[(f'mass_band_{i}',np.digitize(te.gross_weight_t,[2,4,8,15,25])==i) for i in range(6)]
            for tag,mask in masks:
                if sum(mask)>1:subsets.append(dict(model=name,subset=tag,**metrics(te.gross_weight_t[mask].to_numpy(),p[np.asarray(mask)])))
            e=np.abs(np.log(ca.gross_weight_t)-np.log(pc));q=float(np.sort(e)[min(int(np.ceil((len(e)+1)*.9)),len(e))-1]);lo=p*np.exp(-q);hi=p*np.exp(q)
            intervals[name]=dict(n_calibration=len(e),q=q,coverage=float(np.mean((te.gross_weight_t>=lo)&(te.gross_weight_t<=hi))*100),mean_width_t=float(np.mean(hi-lo)))
            if t=='memory':joblib.dump(m,OUT/'results'/'compact_physics_memory.joblib')
        pd.DataFrame(rows).to_csv(OUT/'results'/'compact_physics_test_metrics.csv',index=False);preds.to_csv(OUT/'results'/'compact_physics_test_predictions.csv',index=False);pd.DataFrame(subsets).to_csv(OUT/'results'/'compact_physics_subgroups.csv',index=False)
        (OUT/'results'/'compact_physics_intervals.json').write_text(json.dumps(intervals,indent=2),encoding='utf8')
        comparisons={t:bootstrap_by_day(te,preds.compact_physics_memory.to_numpy(),preds['compact_physics_'+t].to_numpy()) for t in ['none','instant']}
        (OUT/'results'/'compact_physics_bootstrap.json').write_text(json.dumps(comparisons,indent=2),encoding='utf8')
        print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
