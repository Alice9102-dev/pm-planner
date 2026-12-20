"""Data helpers with no PyTorch dependency (used by the app)."""
import numpy as np, pandas as pd
W, CAP = 30, 125
COLS = ["id","cycle","o1","o2","o3"] + [f"s{i}" for i in range(1,22)]
SENS = [f"s{i}" for i in (2,3,4,7,8,9,11,12,13,14,15,17,20,21)]
def load(name): return pd.read_csv(f"data/{name}_FD001.txt", sep=r"\s+", header=None, names=COLS)

def windows(df, stats, last_only=False):
    X, y, ids = [], [], []
    for i, g in df.groupby("id"):
        a = ((g[SENS] - stats[0]) / stats[1]).values.astype("float32")
        a = np.pad(a, ((max(0, W-len(a)), 0), (0, 0)), mode="edge")
        for e in ([len(a)] if last_only else range(W, len(a)+1)):
            X.append(a[e-W:e]); y.append(min(len(a)-e, CAP)); ids.append(i)
    return np.stack(X), np.array(y, "float32"), np.array(ids)

def features(X):
    t = np.arange(W) - (W-1)/2
    return np.hstack([X.mean(1), X.std(1), (X * t[None,:,None]).sum(1) / (t**2).sum()])


def metrics(p, y):
    return {"MAE": round(float(np.abs(p-y).mean()), 2), "RMSE": round(float(((p-y)**2).mean()**.5), 2)}

