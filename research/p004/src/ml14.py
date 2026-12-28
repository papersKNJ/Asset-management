from pathlib import Path
import os,sys
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[v]='1'
R=Path(__file__).resolve().parents[1]/'runs/R014'
sys.path.insert(0,str(R/'lib'))
from forecast13 import base,breadth,targets,fit,auc,S,ROOT,np,pd,holm
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.exceptions import ConvergenceWarning
import xgboost as xgb
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit
import warnings
warnings.simplefilter('error',ConvergenceWarning)
D=S/'R014'
labels=targets+['up_entry']
trees=['rf','xgb','lgb','blend']
versions=['mean','base','all8','reg','enet','rf','xgb','lgb','blend','blocked','reg_m','enet_m','rf_m','xgb_m','lgb_m','blend_m']
def estimate(x,y,z,binary,full):
    mu=x.mean(0);sd=x.std(0)
    assert np.all(sd>0)
    u=(x-mu)/sd;v=(z-mu)/sd
    n=len(x);c=y.mean();s=y.std()
    if binary:
        def obj(b):
            eta=u@b[1:]+b[0]
            resid=expit(eta)-y
            loss=np.mean(np.logaddexp(0,eta)-y*eta)+.005*b[1:]@b[1:]
            return loss,np.r_[resid.mean(),u.T@resid/n+.01*b[1:]]
        sol=minimize(obj,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500})
        assert sol.success
        reg=expit(sol.x[0]+v@sol.x[1:])
    else:
        reg=c+v@np.linalg.solve(u.T@u+n*.1*np.eye(len(mu)),u.T@(y-c))
    enet=ElasticNet(alpha=.05,l1_ratio=.5,max_iter=5000,tol=1e-7).fit(u,(y-c)/s)
    aux=c+s*enet.predict(v)
    if binary:aux=aux.clip(0,1)
    rf=(RandomForestClassifier if binary else RandomForestRegressor)(n_estimators=64,max_depth=3,min_samples_leaf=.05,
         max_features=.7,n_jobs=1,random_state=4001).fit(x,y)
    r=rf.predict_proba(z)[:,1] if binary else rf.predict(z)
    leaf=max(10,int(n*.03))
    params=dict(max_depth=2,eta=.04,reg_lambda=5,seed=4001,nthread=1,tree_method='hist',
                min_child_weight=leaf*(.25 if binary else 1),objective='binary:logistic' if binary else 'reg:squarederror')
    train=xgb.DMatrix(x,label=y,nthread=1)
    model=xgb.train(params,train,num_boost_round=60)
    a=model.inplace_predict(z)
    if full:
        params['interaction_constraints']='[[0,1,2,3,4],[5,6,7,8,9,10,11,12]]'
        blocked=xgb.train(params,train,num_boost_round=60)
    tr=lgb.Dataset(x,label=y,params={'max_bin':255})
    light=lgb.train(dict(num_threads=1,objective='binary' if binary else 'regression',learning_rate=.04,
        max_depth=2,num_leaves=4,lambda_l2=5,min_data_in_leaf=leaf,seed=4001,verbosity=-1,
        force_col_wise=True,deterministic=True),tr,num_boost_round=60)
    b=light.predict(z,num_threads=1)
    res=dict(reg=reg,enet=aux,rf=r,xgb=a,lgb=b,blend=(r+a+b)/3)
    if full:res['blocked']=blocked.inplace_predict(z)
    return res
def monthjob(args):
    tag,month=args
    panel=pd.read_csv(S/'R013'/(tag+'.csv'))
    sub=panel[panel.signal.str[:7]==month]
    train=panel[panel.exit<sub.signal.iloc[0]]
    assert len(train)>=252
    parts=[]
    for name in labels:
        binary=name in ['reversal','up_entry']
        a,b=(train[train.down],sub[sub.down]) if binary else (train,sub)
        if not len(b):continue
        y=a[name].to_numpy()
        preds={'signal':b.signal.to_numpy(),'target':name,'last_exit':a.exit.iloc[-1],'train_n':len(a),
               'actual':b[name].to_numpy(),'mean':y.mean()}
        for full in [False,True]:
            cols=base+breadth if full else base
            x=np.ascontiguousarray(a[cols],dtype=float)
            z=np.ascontiguousarray(b[cols],dtype=float)
            linear=fit(x,y,z)
            preds['all8' if full else 'base']=linear.clip(0,1) if binary else linear
            for m,arr in estimate(x,y,z,binary,full).items():preds[m if full else m+'_m']=arr
        parts.append(pd.DataFrame(preds))
    return pd.concat(parts,ignore_index=True)
def jobs(tag):
    f=pd.read_csv(S/'R013'/(tag+'_forecasts.csv'))
    return [(tag,m) for m in sorted(f.signal.str[:7].unique())]
def run():
    from concurrent.futures import ProcessPoolExecutor
    tasks=jobs('observed')+jobs('supplemental')
    res={tag:[] for tag in ['observed','supplemental']}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,((tag,m),v) in enumerate(zip(tasks,pool.map(monthjob,tasks)),1):
            res[tag].append(v)
            if i%15==0:print(i,len(tasks),tag,m,flush=True)
            if i==len(tasks) or tasks[i][0]!=tag:
                df=pd.concat(res[tag],ignore_index=True).sort_values(['target','signal']).reset_index(drop=True)
                ref=pd.read_csv(S/'R013'/(tag+'_forecasts.csv'))
                ref=ref[(ref.scope=='daily')|ref.target.isin(['up_entry','reversal'])].sort_values(['target','signal']).reset_index(drop=True)
                keys=['signal','target','actual','last_exit','train_n','mean','base','all8']
                pd.testing.assert_frame_equal(df[keys],ref[keys],rtol=0,atol=1e-7)
                assert np.isfinite(df[versions]).all().all()
                df.to_csv(D/(tag+'.csv'),index=False)
                print(tag,len(df),'matched',flush=True)
if __name__=='__main__':run()
