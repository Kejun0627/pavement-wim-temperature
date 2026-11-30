"""Reproduce the supplied, previously exposed random split; secondary evidence only."""
import json
import numpy as np
import pandas as pd
from experiment import OUT,load_data,WeightModel,metrics

def main():
    d=load_data();y=d.gross_weight_t.to_numpy();band=np.digitize(y,[2,4,8,15,25]);rng=np.random.RandomState(20260802)
    hold=np.zeros(len(d),bool)
    for k in np.unique(band):
        ix=np.flatnonzero(band==k);hold[rng.choice(ix,max(1,int(round(.2*len(ix)))),replace=False)]=True
    configs=json.loads((OUT/'results'/'frozen_selection.json').read_text());rows=[];pred=d.loc[hold,['ts','gross_weight_t']].copy()
    for name in ['legacy_RF14','sensor_memory_flexible','sensor_memory_equivariant','assisted_memory_flexible','typed_memory_flexible','typed_memory_equivariant']:
        m=WeightModel(configs[name]).fit(d[~hold]);p=m.predict(d[hold]);rows.append(dict(model=name,**metrics(y[hold],p)));pred[name]=p
    pd.DataFrame(rows).to_csv(OUT/'results'/'historical_random_metrics.csv',index=False);pred.to_csv(OUT/'results'/'historical_random_predictions.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
