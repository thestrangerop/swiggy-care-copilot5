import json
from functools import lru_cache
import pandas as pd
import joblib
from src.features import build_features
from pathlib import Path
CONFIG=Path('models/config.json')
RISK_THRESHOLD=json.loads(CONFIG.read_text())['threshold'] if CONFIG.exists() else None
@lru_cache(None)
def load_model(version='v2'):
    if version not in ('v1','v2'): raise ValueError('Unknown version')
    return joblib.load(f'models/model_{version}.pkl')
def _predict(df):
    d=build_features(df); mapping=pd.read_csv('data/processed/customer_segments.csv',dtype={'segment':str}); d=d.merge(mapping,on='customer_id',how='left'); d['segment']=d.segment.fillna('unknown'); config=json.loads(CONFIG.read_text()); x=d.reindex(columns=config['columns'],fill_value=0); return load_model().predict_proba(x)[:,1]
def predict_one(order_dict): return float(_predict(pd.DataFrame([order_dict]))[0])
def predict_batch(input_csv,output_csv):
    d=pd.read_csv(input_csv); p=_predict(d); result=pd.DataFrame({'order_id':d.order_id,'risk_probability':p,'risky':p>=RISK_THRESHOLD}); result.to_csv(output_csv,index=False); return result
