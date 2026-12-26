import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from steel import FEATURES,gp,optimize,plt,joblib
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance

TARGETS=['yield strength','tensile strength','elongation']

def pareto(y):
    return np.array([not np.any(np.all(y>=v,axis=1)&np.any(y>v,axis=1)) for v in y])

def utility(y):
    return .5*y[:,0]/2000+.5*y[:,1]/20

def run(csv,out,budget=20,seeds=30):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(csv)[FEATURES+TARGETS].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).drop_duplicates()
    df=df[(df[FEATURES]>=0).all(axis=1)&(df[FEATURES].sum(axis=1)<100)].reset_index(drop=True)
    x=df[FEATURES]
    groups=pd.util.hash_pandas_object(x.round(5),index=False).to_numpy()
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,groups=groups))
    metrics=[];importance=[];models={}
    for target in TARGETS:
        y=df[target]
        valid=y.notna()&(y>=0 if target=='elongation' else y>0)
        a=tr[valid.iloc[tr]];b=te[valid.iloc[te]]
        fits=[]
        for name,model,params in [('baseline',DummyRegressor(),{}),
                                  ('forest',RandomForestRegressor(n_estimators=80,random_state=42),{'min_samples_leaf':[1,3,5],'max_features':[.7,1.]}),
                                  ('gp',gp(),{})]:
            search=GridSearchCV(model,params,cv=GroupKFold(4),scoring='neg_mean_absolute_error')
            search.fit(x.iloc[a],y.iloc[a],groups=groups[a])
            fits.append((name,search))
        best=max(fits,key=lambda item:item[1].best_score_)[0]
        for name,search in fits:
            pred=search.predict(x.iloc[b])
            metrics.append(dict(target=target,model=name,selected=name==best,
                                cv_mae=-search.best_score_,mae=mean_absolute_error(y.iloc[b],pred),
                                rmse=np.sqrt(mean_squared_error(y.iloc[b],pred)),r2=r2_score(y.iloc[b],pred),
                                train=len(a),test=len(b),params=str(search.best_params_)))
            if name==best:
                models[target]=search.best_estimator_
                imp=permutation_importance(search,x.iloc[b],y.iloc[b],scoring='neg_mean_absolute_error',n_repeats=5,random_state=42)
                importance.extend(dict(target=target,feature=f,importance=m,std=d)
                                  for f,m,d in zip(FEATURES,imp.importances_mean,imp.importances_std))
                fig,ax=plt.subplots()
                ax.scatter(y.iloc[b],pred)
                lo=min(pred.min(),y.iloc[b].min());hi=max(pred.max(),y.iloc[b].max())
                ax.plot([lo,hi],[lo,hi],'k--')
                unit='%' if target=='elongation' else 'MPa'
                ax.set(xlabel=f'Measured ({unit})',ylabel=f'Predicted ({unit})',title=target)
                fig.tight_layout();fig.savefig(out/(target.replace(' ','_')+'.png'));plt.close(fig)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(importance).to_csv(out/'importance.csv',index=False)
    joblib.dump(models,out/'models.joblib')
    pool=df.dropna(subset=TARGETS).query('`yield strength` > 0 and `tensile strength` >= `yield strength` and elongation >= 0').groupby(FEATURES,as_index=False)[TARGETS].mean()
    px=pool[FEATURES].to_numpy();y=pool[['tensile strength','elongation']].to_numpy()
    score=utility(y);budget=min(budget,len(pool))
    traces=[];finals=[]
    for seed in range(seeds):
        seen,trace=optimize(px,score,budget,seed)
        initial=np.random.default_rng(seed).choice(len(px),size=min(5,budget),replace=False)
        remaining=np.setdiff1d(np.arange(len(px)),initial)
        order=np.r_[initial,np.random.default_rng(seed+10000).permutation(remaining)[:budget-len(initial)]]
        rand=np.maximum.accumulate(score[order]);bayes=np.array(trace)[:,1]
        traces.extend(dict(seed=seed,evaluation=i+1,bayesian=bayes[i],random=rand[i]) for i in range(budget))
        finals.append(dict(seed=seed,bayesian=bayes[-1],random=rand[-1],difference=bayes[-1]-rand[-1]))
    t=pd.DataFrame(traces);t.to_csv(out/'search_traces.csv',index=False)
    f=pd.DataFrame(finals);f.to_csv(out/'search_summary.csv',index=False)
    pool.loc[pareto(y)].to_csv(out/'pareto.csv',index=False)
    fig,ax=plt.subplots()
    for key in ['bayesian','random']:
        grp=t.groupby('evaluation')[key];means=grp.mean()
        ax.plot(means.index,means,label=key)
        ax.fill_between(means.index.to_numpy(),grp.quantile(.1).to_numpy(),grp.quantile(.9).to_numpy(),alpha=.15)
    ax.legend();ax.set(xlabel='Evaluations',ylabel='Best weighted utility')
    fig.tight_layout();fig.savefig(out/'search.png');plt.close(fig)
    fig,ax=plt.subplots();ax.scatter(y[:,0],y[:,1],alpha=.4)
    ax.scatter(*y[pareto(y)].T,label='Observed Pareto front')
    ax.set(xlabel='UTS (MPa)',ylabel='Elongation (%)');ax.legend()
    fig.tight_layout();fig.savefig(out/'pareto.png');plt.close(fig)
    summary=dict(rows=len(df),pool=len(pool),seeds=seeds,budget=budget,
                 bayesian_mean=float(f.bayesian.mean()),random_mean=float(f.random.mean()),
                 wins=int((f.difference>0).sum()),ties=int((f.difference==0).sum()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',default='data/steel_strength.csv')
    parser.add_argument('--out',default='advanced_results')
    parser.add_argument('--budget',type=int,default=20)
    parser.add_argument('--seeds',type=int,default=30)
    a=parser.parse_args()
    if a.budget<1 or a.seeds<1: parser.error('budget and seeds must be positive')
    run(a.csv,a.out,a.budget,a.seeds)
