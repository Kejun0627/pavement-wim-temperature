"""Compact typed-assisted comparator; development data only.

Uses the legacy 14 descriptors (including WIM speed/axle count), training-defined
axle-type one-hot columns, and causal temperature features. This is an accuracy
comparator, not a novel method or a vibration-only deployment claim. CatBoost
regresses log(weight) using RMSE or MAE; model selection uses validation MAPE.
No calibration/test event targets or predictors enter fit, tuning or scoring.
"""
from pathlib import Path
import json, time, os
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from experiment import OUT as RUN, BASE, THERM, metrics, load_data

ROOT=Path(__file__).resolve().parents[2]
OUT=RUN/'results'

class CompactModel:
    """Serializable frozen compact comparator; input uses named dataframe fields."""
    def __init__(self,config):self.config=config
    def matrix(self,d):
        x=d.copy()
        for at in self.config['axle_type_categories']:
            x['type_'+at]=(x.axle_type.astype(str)==at).astype(float)
        return x[self.config['columns']]
    def fit(self,d):
        self.imputer=SimpleImputer(strategy='median')
        x=self.imputer.fit_transform(self.matrix(d))
        c=self.config
        self.model=CatBoostRegressor(**{k:c[k] for k in ['iterations','depth','learning_rate','l2_leaf_reg','loss_function','random_seed','thread_count']},verbose=False,allow_writing_files=False)
        self.model.fit(x,np.log(d.gross_weight_t.to_numpy(float)))
        return self
    def predict(self,d):
        x=self.imputer.transform(self.matrix(d))
        return np.exp(np.clip(self.model.predict(x),-10,10))

def load_development():
    all_events=load_data()
    d=all_events[all_events.split.isin(['train','validation'])].copy()
    tr=d.split=='train';va=d.split=='validation'
    types=sorted(d.loc[tr,'axle_type'].astype(str).unique().tolist())
    for at in types:d['type_'+at]=(d.axle_type.astype(str)==at).astype(float)
    return d,tr,va,types

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d,tr,va,types=load_development();rows=[];selected={}
    y=np.log(d.gross_weight_t.to_numpy(float))
    for temperature in ['none','instant','memory']:
        cols=list(BASE)+['type_'+at for at in types]
        if temperature=='instant':cols+=['T_plate_mean','T_air','thermal_contrast']
        elif temperature=='memory':cols+=list(THERM)
        imputer=SimpleImputer(strategy='median')
        xtr=imputer.fit_transform(d.loc[tr,cols]);xva=imputer.transform(d.loc[va,cols])
        for loss in ['RMSE','MAE']:
            for depth in [4,6]:
                start=time.time()
                cfg=dict(name=f'compact_typed_{temperature}_log{loss}_depth{depth}',family=f'compact_typed_{temperature}',scope='typed_assisted',temperature=temperature,algorithm='catboost',log_target=True,loss_function=loss,depth=depth,iterations=700,learning_rate=.035,l2_leaf_reg=5,random_seed=42,thread_count=2,columns=cols,axle_type_categories=types)
                m=CatBoostRegressor(iterations=700,depth=depth,learning_rate=.035,l2_leaf_reg=5,loss_function=loss,random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
                m.fit(xtr,y[tr]);pred=np.exp(np.clip(m.predict(xva),-10,10))
                row={k:v for k,v in cfg.items() if k not in ['columns','axle_type_categories']}
                row.update(metrics(d.loc[va,'gross_weight_t'].to_numpy(float),pred));row['n_features']=len(cols);row['seconds']=time.time()-start
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT/'compact_validation.csv',index=False)
                print(f"{len(rows)}/12 {cfg['name']} validation MAPE={row['MAPE']:.5f}%",flush=True)
                if temperature not in selected or row['MAPE']<selected[temperature]['validation_MAPE']:
                    selected[temperature]={'config':cfg,'validation_MAPE':row['MAPE'],'validation_metrics':metrics(d.loc[va,'gross_weight_t'].to_numpy(float),pred)}
    protocol=dict(train_count=int(tr.sum()),validation_count=int(va.sum()),selection_metric='validation MAPE',n_candidates=12,calibration_test_access=False,feature_preprocessing='median imputation fitted on train; legacy features in original units; axle categories determined using training predictors only',selected=selected)
    (OUT/'compact_config.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__':main()
