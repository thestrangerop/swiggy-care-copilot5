import re
import pandas as pd
from src.predict import predict_one,RISK_THRESHOLD
from src.rag import retrieve

def get_order_details(order_id):
    """Return delivery details or an error."""
    if not re.fullmatch(r'ORD\d{6}',order_id): return {'error':'Malformed order ID'}
    d=pd.read_csv('data/processed/orders_clean.csv'); rows=d[d.order_id==order_id]
    if rows.empty: return {'error':'Order not found'}
    r=rows.iloc[0]; keys=['order_id','city','payment_mode','promised_eta_min','actual_delivery_min','order_value_inr','membership_level']; out=r[keys].to_dict(); out['delay_min']=int(r.actual_delivery_min-r.promised_eta_min); return out
def check_delay_compensation(order_id):
    """Apply the P01 compensation boundaries."""
    d=get_order_details(order_id)
    if 'error' in d: return d
    delay=d['delay_min']; return {'order_id':order_id,'delay_min':delay,'amount_inr':100 if delay>=60 else 50 if delay>=30 else 0,'policy_id':'P01'}
def predict_refund_risk(order_id):
    """Score an existing order using the champion."""
    d=get_order_details(order_id)
    if 'error' in d: return d
    row=pd.read_csv('data/processed/orders_clean.csv').query('order_id == @order_id').iloc[0].to_dict(); p=predict_one(row); return {'risk_probability':p,'risky':p>=RISK_THRESHOLD}
def search_policy(query):
    """Retrieve three policy sections."""
    return {'results':retrieve(query)}
