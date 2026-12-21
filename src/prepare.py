from src.data import read_orders,audit_orders,clean_orders
from src.features import build_features
from src.segments import segment_orders

def main():
    raw=read_orders('data/raw/orders.csv'); audit=audit_orders(raw); clean=clean_orders(raw); clean.to_csv('data/processed/orders_clean.csv',index=False); f=build_features(clean); f.to_csv('data/processed/orders_features.csv',index=False); segment_orders(f)
    with open('docs/data_audit.md','w') as out:
        out.write('# Data audit\n\n'+ '\n\n'.join(f'{k}\n```\n{v}\n```' for k,v in audit.items())+'\nMedian imputation is robust to extremes. Outliers are retained as potential genuine orders. Cleaning and segmentation use all rows by brief design; scaling belongs inside training folds. Membership uses Basic=0, Silver=1, Gold=2 rather than alphabetical order. Distance edges: 2, 5, 8 km.')
    cols=['order_value_inr','delivery_distance_km','actual_delivery_min','restaurant_rating']; lines=['# EDA',str(clean[cols].describe()),str(clean[cols].skew()),str(clean.select_dtypes('number').corr().refund_requested.sort_values(key=abs,ascending=False))]
    for c in cols:
        q1,q3=clean[c].quantile([.25,.75]); lines.append(f'{c} IQR outliers: {(~clean[c].between(q1-1.5*(q3-q1),q3+1.5*(q3-q1))).sum()}')
    for c in ['city_tier','payment_mode','weather']: lines.append(str(clean.groupby(c).refund_requested.mean()*100))
    open('docs/eda_findings.md','w').write('\n\n'.join(lines))
if __name__=='__main__': main()
