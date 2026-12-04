"""CMP6202 worked example: historical outpatient utilisation classification.
AI assistance: OpenAI ChatGPT (2026) helped create the code and documentation.
Dataset: RAND HIE, public-domain subset distributed by statsmodels.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.inspection import permutation_importance
ROOT = Path(__file__).resolve().parent
SEED = 42
RAW_FEATURES = ['lncoins','idp','lpi','fmde','physlm','disea','hlthg','hlthf','hlthp']
# Exclude two variables whose observed values conflict with their documentation.
FEATURES = [c for c in RAW_FEATURES if c not in ['physlm','disea']]

def prepare(raw):
    # Identical rows may be different people or repeated observations; retain counts.
    assert list(raw.columns) == ['mdvis'] + RAW_FEATURES
    assert raw.notna().all().all() and np.isfinite(raw).all().all()
    assert (raw.mdvis >= 0).all() and (raw.mdvis % 1 == 0).all()
    assert (raw[['idp','hlthg','hlthf','hlthp']].isin([0,1])).all().all()
    assert (raw[['hlthg','hlthf','hlthp']].sum(axis=1) <= 1).all()
    sample = raw.sample(n=5000, random_state=SEED).reset_index(drop=True)
    X = sample[FEATURES]
    y = (sample.mdvis >= 4).astype(int)
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return sample, X, y, groups

def split_data(X,y,g):
    # Grouping prevents exactly matching predictor profiles crossing partitions.
    tr, te = next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(X,y,g))
    assert not set(g[tr]).intersection(g[te])
    cv = list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1).split(X.iloc[tr],y.iloc[tr],g[tr]))
    for a,b in cv:
        assert not set(g[tr][a]).intersection(g[tr][b])
        assert y.iloc[tr].iloc[a].nunique() == y.iloc[tr].iloc[b].nunique() == 2
    return tr,te,cv

def metrics(model,X,y):
    p=model.predict(X); proba=model.predict_proba(X)[:,1]
    return dict(accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),roc_auc=roc_auc_score(y,proba))

def main():
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    raw=pd.read_csv(ROOT/'data/randhie.csv')
    sample,X,y,g=prepare(raw); tr,te,cv=split_data(X,y,g)
    a,b=X.iloc[tr],X.iloc[te]; c,d=y.iloc[tr],y.iloc[te]
    facts=dict(raw_rows=len(raw),raw_duplicates=int(raw.duplicated().sum()),sample_rows=len(sample),sample_duplicates=int(sample.duplicated().sum()),unique_profiles=int(len(set(g))),train_rows=len(tr),test_rows=len(te),train_positive=int(c.sum()),test_positive=int(d.sum()),train_mean_visits=float(sample.mdvis.iloc[tr].mean()),train_median_visits=float(sample.mdvis.iloc[tr].median()),train_max_visits=int(sample.mdvis.iloc[tr].max()),fractional_physlm=int((~raw.physlm.isin([0,1])).sum()),fractional_disea=int((raw.disea%1!=0).sum()),group_overlap=0)
    (out/'facts.json').write_text(json.dumps(facts,indent=2))
    train=sample.iloc[tr].copy(); train['high_use']=c.to_numpy()
    train.to_csv(out/'training.csv',index=False); sample.iloc[te].to_csv(out/'test.csv',index=False)
    train.groupby('high_use')[FEATURES].mean().to_csv(out/'class_means.csv')
    train[FEATURES+['high_use']].corr().to_csv(out/'correlations.csv')
    for col in ['physlm','idp','hlthg','hlthf','hlthp']:
        train.groupby(col).high_use.agg(['count','mean']).to_csv(out/f'{col}_rates.csv')
    fig,ax=plt.subplots(figsize=(7,3.2)); ax.hist(train.mdvis,bins=np.arange(-.5,21.5,1)); ax.axvline(3.5,ls='--',color='black'); ax.set(xlabel='Outpatient visits (0–20 shown)',ylabel='Training records',title='Visit count distribution'); fig.tight_layout(); fig.savefig(out/'visits.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3.2)); rates=train.groupby('idp').high_use.mean(); ax.bar(['Other plan','Individual deductible'],rates); ax.set(ylim=(0,1),ylabel='Proportion with ≥4 visits',title='Historical utilisation by plan'); fig.tight_layout(); fig.savefig(out/'limitation.png',dpi=150); plt.close(fig)
    # Fit all preprocessing within each training fold; use identical folds for all models.
    logistic=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED))
    forest=RandomForestClassifier(n_estimators=64,random_state=SEED,n_jobs=1)
    specs={'Dummy':(DummyClassifier(strategy='most_frequent'),{}),'Logistic':(logistic,{'logisticregression__C':[0.1,1,10],'logisticregression__class_weight':[None,'balanced']}),'Forest':(forest,{'max_depth':[5,None],'min_samples_leaf':[1,8],'class_weight':[None,'balanced']})}
    rows=[]; fits={}
    for name,(est,grid) in specs.items():
        search=GridSearchCV(est,grid,scoring='balanced_accuracy',cv=cv,n_jobs=2,refit=True,error_score='raise',return_train_score=True)
        search.fit(a,c); fits[name]=search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(out/f'{name}_cv.csv',index=False)
        rows.append(dict(model=name,cv_balanced_accuracy=search.best_score_,cv_sd=search.cv_results_['std_test_score'][search.best_index_],params=str(search.best_params_),**{'train_'+k:v for k,v in metrics(search.best_estimator_,a,c).items()},**{'test_'+k:v for k,v in metrics(search.best_estimator_,b,d).items()}))
    results=pd.DataFrame(rows); results.to_csv(out/'metrics.csv',index=False)
    best=results.loc[results.cv_balanced_accuracy.idxmax(),'model']; model=fits[best]
    pred=pd.DataFrame({'actual':d.to_numpy(),'prediction':model.predict(b),'probability':model.predict_proba(b)[:,1]}); pred.to_csv(out/'predictions.csv',index=False)
    cm=confusion_matrix(d,pred.prediction); (out/'selection.json').write_text(json.dumps({'best':best,'confusion_matrix':cm.tolist()},indent=2))
    fig,ax=plt.subplots(figsize=(5.1,3.6)); ConfusionMatrixDisplay(cm,display_labels=['<4','≥4']).plot(ax=ax,colorbar=False); ax.set_title(best+' – held-out records'); fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3.5)); results.set_index('model')[['cv_balanced_accuracy','test_balanced_accuracy']].plot.bar(ax=ax,rot=0); ax.set(ylim=(0,1),ylabel='Balanced accuracy',title='Grouped model comparison'); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.6));
    for name,est in fits.items(): RocCurveDisplay.from_estimator(est,b,d,name=name,ax=ax)
    ax.plot([0,1],[0,1],'--',color='grey'); fig.tight_layout(); fig.savefig(out/'roc.png',dpi=150); plt.close(fig)
    imp=permutation_importance(model,b,d,scoring='balanced_accuracy',n_repeats=8,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({'feature':FEATURES,'mean':imp.importances_mean,'sd':imp.importances_std}).sort_values('mean')
    importance.to_csv(out/'importance.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3.5)); ax.barh(importance.feature,importance['mean']); ax.set(xlabel='Decrease in balanced accuracy',title='Holdout permutation importance (diagnostic only)'); fig.tight_layout(); fig.savefig(out/'importance.png',dpi=150); plt.close(fig)
    print(json.dumps(facts,indent=2)); print(results.to_string(index=False)); print(best,cm)

if __name__=='__main__': main()
