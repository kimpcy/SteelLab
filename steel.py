"""Steel mechanical-property modeling and retrospective discrete Bayesian search."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = 'c mn si cr ni mo v n nb co w al ti'.split()
TARGETS = ['yield strength', 'tensile strength']
def gp():
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(
        kernel=Matern(length_scale=2, nu=2.5) + WhiteKernel(.05),
        optimizer=None, normalize_y=True, random_state=42))
def optimize(x, y, budget=20, seed=42):
    """Retrospective selection: y is revealed only for queried candidates."""
    rng = np.random.default_rng(seed)
    budget = min(budget, len(y))
    seen = list(rng.choice(len(y), size=min(5, budget), replace=False))
    trace = [(i+1, float(np.max(y[seen[:i+1]]))) for i in range(len(seen))]
    while len(seen) < budget:
        model = gp().fit(x[seen], y[seen])
        remaining = np.setdiff1d(np.arange(len(y)), seen)
        mu, std = model.predict(x[remaining], return_std=True)
        std = np.maximum(std, 1e-12)
        improvement = mu - max(y[seen])
        z = improvement/std
        acquisition = improvement*norm.cdf(z)+std*norm.pdf(z)
        seen.append(int(remaining[np.argmax(acquisition)]))
        trace.append((len(seen), float(max(y[seen]))))
    return seen, trace
def demo():
    rng = np.random.default_rng(42)
    limits = np.array([.4,2,1,15,12,4,1,.1,.5,3,2,1,.5])
    x = rng.uniform(0,1,(240,len(FEATURES)))*limits
    df = pd.DataFrame(x,columns=FEATURES)
    y = 850 + 650*x[:,0]+45*x[:,5]+15*x[:,3]+rng.normal(0,45,len(x))
    df[TARGETS[0]]=y
    df[TARGETS[1]]=y+100+50*x[:,1]
    return df
def load(path):
    df = pd.read_csv(path) if path else demo()
    df.columns = df.columns.str.strip().str.lower()
    required = FEATURES+TARGETS
    if not set(required).issubset(df):
        raise ValueError(f'Missing columns: {set(required)-set(df)}')
    df = df[required].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().drop_duplicates()
    valid = (df[FEATURES]>=0).all(axis=1)&(df[FEATURES].sum(axis=1)<100)&(df[TARGETS[0]]>0)&(df[TARGETS[1]]>=df[TARGETS[0]])
    df = df[valid].reset_index(drop=True)
    if len(df)<40: raise ValueError('Need at least 40 valid rows.')
    return df
def run(path, out, budget):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=load(path); x=df[FEATURES];groups=pd.util.hash_pandas_object(x.round(5),index=False).to_numpy()
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,groups=groups))
    rows=[]; models={}
    for target in TARGETS:
        y=df[target]
        candidates={'baseline':DummyRegressor(),
                    'random_forest':RandomForestRegressor(n_estimators=120,min_samples_leaf=2,random_state=42,n_jobs=2),
                    'gaussian_process':gp()}
        score={k:float(-cross_val_score(v,x.iloc[tr],y.iloc[tr],groups=groups[tr],cv=GroupKFold(4),scoring='neg_mean_absolute_error').mean()) for k,v in candidates.items()}
        selected=min(score,key=score.get)
        for k,m in candidates.items():
            m.fit(x.iloc[tr],y.iloc[tr]);p=m.predict(x.iloc[te])
            rows.append(dict(target=target,model=k,selected=k==selected,cv_mae=score[k],mae=mean_absolute_error(y.iloc[te],p),rmse=np.sqrt(mean_squared_error(y.iloc[te],p)),r2=r2_score(y.iloc[te],p)))
            if k==selected:
                models[target]=m
                fig,ax=plt.subplots();ax.scatter(y.iloc[te],p,alpha=.7)
                lo=min(y.iloc[te].min(),p.min());hi=max(y.iloc[te].max(),p.max());ax.plot([lo,hi],[lo,hi],'k--')
                ax.set(xlabel='Measured (MPa)',ylabel='Predicted (MPa)',title=target)
                fig.tight_layout();fig.savefig(out/(target.replace(' ','_')+'.png'));plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    joblib.dump(models,out/'models.joblib')
    pool=df.groupby(FEATURES,as_index=False)[TARGETS].mean();px=pool[FEATURES].to_numpy();py=pool[TARGETS[1]].to_numpy()
    seen,trace=optimize(px,py,budget)
    pool.iloc[[seen[int(np.argmax(py[seen]))]]].to_csv(out/'best_observed_candidate.csv',index=False)
    t=pd.DataFrame(trace,columns=['evaluations','best_uts'])
    random_curves=[]
    for seed in range(30):
        order=np.random.default_rng(seed).permutation(len(py))[:len(t)]
        random_curves.append(np.maximum.accumulate(py[order]))
    t['random_mean']=np.mean(random_curves,axis=0);t.to_csv(out/'optimization.csv',index=False)
    fig,ax=plt.subplots();ax.plot(t.evaluations,t.best_uts,label='Bayesian search');ax.plot(t.evaluations,t.random_mean,label='Random search mean (30 runs)')
    ax.set(xlabel='Evaluations',ylabel='Best observed UTS (MPa)');ax.legend();fig.tight_layout();fig.savefig(out/'optimization.png');plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv');p.add_argument('--out',default='results');p.add_argument('--budget',type=int,default=20)
    a=p.parse_args()
    if a.budget<1: p.error('budget must be positive')
    run(a.csv,a.out,a.budget)
