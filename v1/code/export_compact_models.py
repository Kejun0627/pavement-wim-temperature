"""Export frozen compact no/instant-temperature models using days 1-21 only.
No test scoring or configuration selection; existing final metrics are untouched.
"""
import json, hashlib
import joblib
from compact_baselines import load_development, CompactModel, OUT

def main():
    path=OUT/'compact_config.json';frozen=json.loads(path.read_text(encoding='utf-8'))
    d,_,_,_=load_development()
    records={}
    for temperature in ['none','instant']:
        cfg=frozen['selected'][temperature]['config']
        model=CompactModel(cfg).fit(d)
        target=OUT/f'compact_{temperature}.joblib';joblib.dump(model,target)
        records[temperature]={'path':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'config':cfg,'fit_count':len(d)}
        print(f'Exported {target.name} from frozen configuration',flush=True)
    (OUT/'compact_exports.json').write_text(json.dumps({'selection_on_test':False,'test_scoring_performed':False,'frozen_config_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'models':records},indent=2),encoding='utf-8')

if __name__=='__main__':main()
