import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
COLS=['orders_last_90d','avg_order_value_inr','customer_tenure_days']
def segment_orders(df):
    c=df[['customer_id']+COLS].drop_duplicates('customer_id').copy(); scaler=StandardScaler(); x=scaler.fit_transform(c[COLS]); results=[]
    for k in range(2,7):
        m=KMeans(n_clusters=k,random_state=42,n_init=10).fit(x); results.append((k,m.inertia_,silhouette_score(x,m.labels_)))
    k=max(results,key=lambda r:r[2])[0]; m=KMeans(n_clusters=k,random_state=42,n_init=10).fit(x); c['segment']=m.labels_.astype(str)
    mapping=c[['customer_id','segment']]; mapping.to_csv('data/processed/customer_segments.csv',index=False); joblib.dump((scaler,m),'models/segmenter.pkl')
    joined=df.merge(mapping,on='customer_id',validate='many_to_one'); joined.to_csv('data/processed/orders_model.csv',index=False)
    return joined,results,c
