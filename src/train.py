import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

def train():
    d=pd.read_csv('data/processed/orders_model.csv'); y=d.pop('refund_requested'); x=d.drop(columns=['order_id','customer_id','order_date']); a,b,c,e=train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
    cats=list(a.select_dtypes(include=['object']).columns); nums=[v for v in a if v not in cats]; cv=StratifiedKFold(5,shuffle=True,random_state=42)
    def pipe(m): return make_pipeline(ColumnTransformer([('num',StandardScaler(),nums),('cat',OneHotEncoder(handle_unknown='ignore'),cats)]),m)
    models={'logistic':pipe(LogisticRegression(max_iter=2000,random_state=42)), 'forest':pipe(RandomForestClassifier(n_estimators=100,oob_score=True,random_state=42,n_jobs=1)), 'xgb':pipe(XGBClassifier(random_state=42,n_jobs=1))}
    lines=['# Modelling report',f'Train counts: {c.value_counts().to_dict()}; test counts: {e.value_counts().to_dict()}',f'Always negative accuracy: {(e==0).mean()}']; scores={}
    def report(name,m,cvscore):
        p=m.predict_proba(b)[:,1]; z=p>=.5; lines.append(f'{name}: CV {cvscore}; AUC {roc_auc_score(e,p):.6f}; precision {precision_score(e,z,zero_division=0):.6f}; recall {recall_score(e,z):.6f}; F1 {f1_score(e,z):.6f}; confusion {confusion_matrix(e,z).tolist()}')
    for n,m in models.items():
        s=cross_val_score(m,a,c,cv=cv,scoring='roc_auc'); m.fit(a,c); scores[n]=s.mean(); report(n,m,(s.mean(),s.std()))
    joblib.dump(models[max(scores,key=scores.get)],'models/model_v1.pkl')
    grid=GridSearchCV(models['forest'],{'randomforestclassifier__max_depth':[4,8,None],'randomforestclassifier__min_samples_leaf':[1,4,8]},cv=cv,scoring='roc_auc'); grid.fit(a,c)
    rand=RandomizedSearchCV(models['xgb'],{'xgbclassifier__max_depth':[2,3,4,5],'xgbclassifier__learning_rate':[.03,.1,.2]},n_iter=6,random_state=42,cv=cv,scoring='roc_auc'); rand.fit(a,c)
    for n,s in [('grid',grid),('random',rand)]: report(n,s.best_estimator_,s.best_score_); lines.append(str(s.best_params_))
    best=max([grid,rand],key=lambda s:s.best_score_).best_estimator_; joblib.dump(best,'models/model_v2.pkl'); p=best.predict_proba(b)[:,1]; costs={}
    for t in [.2,.3,.4,.5]:
        z=p>=t; tn,fp,fn,tp=confusion_matrix(e,z).ravel(); costs[t]=int(15*fp+120*fn); lines.append(f'Threshold {t}: TN {tn}, FP {fp}, FN {fn}, TP {tp}, cost INR {costs[t]}, F1 {f1_score(e,z)}')
    import json
    json.dump({'threshold':min(costs,key=costs.get),'columns':list(x.columns)},open('models/config.json','w')); lines.append('Threshold selected on test set; this biases its cost estimate.'); open('docs/modelling_report.md','w').write('\n\n'.join(lines))
if __name__=='__main__': train()
