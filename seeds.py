"""Repeat training with several seeds.  python seeds.py      (Random Forest only, fast)
python seeds.py --deep   (also LSTM and Transformer: slow, run on your own machine)"""
import sys, json, numpy as np, torch, models as M
from sklearn.ensemble import RandomForestRegressor
def once(seed,deep):
    np.random.seed(seed); torch.manual_seed(seed)
    tr,te=M.load("train"),M.load("test"); truth=np.minimum(np.loadtxt("data/RUL_FD001.txt"),M.CAP)
    val=np.random.permutation(tr.id.unique())[:20]; a,v=tr[~tr.id.isin(val)],tr[tr.id.isin(val)]
    st=(a[M.SENS].mean(),a[M.SENS].std()); X,y,_=M.windows(a,st); Xv,yv,_=M.windows(v,st); Xt,_,_=M.windows(te,st,True)
    out={"RandomForest":M.metrics(RandomForestRegressor(100,min_samples_leaf=5,n_jobs=-1,random_state=seed).fit(M.features(X),y).predict(M.features(Xt)),truth)}
    if deep:
        T=torch.tensor
        for cls in (M.LSTM,M.Transformer):
            net,_=M.fit(cls(),T(X),T(y),T(Xv),T(yv)); out[cls.__name__]=M.metrics(M.mc(net,T(Xt))[0],truth)
    return out
if __name__=="__main__":
    runs=[once(k,"--deep" in sys.argv) for k in range(5)]; res={}
    for n in runs[0]:
        for m in ("MAE","RMSE"):
            v=[r[n][m] for r in runs]; res.setdefault(n,{})[m]=f"{np.mean(v):.2f} ± {np.std(v):.2f}"
    json.dump(res,open("seed_results.json","w")); print(res)
