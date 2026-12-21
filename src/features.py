import pandas as pd

def build_features(df):
    d=df.copy(); date=pd.to_datetime(d.order_date)
    d['order_month']=date.dt.month; d['order_dayofweek']=date.dt.dayofweek; d['is_weekend']=date.dt.dayofweek>=5
    d['delay_min']=d.actual_delivery_min-d.promised_eta_min
    d['delay_ratio']=d.delay_min/d.promised_eta_min
    d['value_per_item']=d.order_value_inr/d.items_count
    d['distance_band']=pd.cut(d.delivery_distance_km,[-float('inf'),2,5,8,float('inf')],labels=['short','medium','long','very_long'])
    d['membership_level_code']=d.membership_level.map({'Basic':0,'Silver':1,'Gold':2})
    return pd.get_dummies(d,columns=['city_tier','cuisine_category','payment_mode','weather'],dtype=int)
