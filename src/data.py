import pandas as pd

def read_orders(path): return pd.read_csv(path)
def read_tickets(path): return pd.read_csv(path)
def audit_orders(df):
    return dict(shape=df.shape,dtypes=df.dtypes.astype(str),missing=df.isna().sum(),duplicates=int(df.duplicated().sum()),describe=df.describe())
def clean_orders(df):
    df=df.drop_duplicates().copy()
    df['order_date']=pd.to_datetime(df.order_date,format='%d-%m-%Y')
    for c in ['restaurant_rating','customer_age']: df[c]=df[c].fillna(df[c].median())
    q1,q3=df.order_value_inr.quantile([.25,.75]); iqr=q3-q1
    df['is_high_value_order']=~df.order_value_inr.between(q1-1.5*iqr,q3+1.5*iqr)
    assert df.order_id.is_unique and not df.isna().any().any()
    return df
