"""Weeks 1-4: data, baseline, LSTM, Transformer, uncertainty."""
import json, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
torch.manual_seed(42); np.random.seed(42)
from data import W, CAP, COLS, SENS, load, windows, features, metrics

class LSTM(nn.Module):
    def __init__(s):
        super().__init__(); s.r = nn.LSTM(14, 48, batch_first=True); s.d = nn.Dropout(.2); s.o = nn.Linear(48, 1)
    def forward(s, x): return s.o(s.d(s.r(x)[0][:, -1])).squeeze(-1)

class Transformer(nn.Module):
    def __init__(s):
        super().__init__(); s.p = nn.Linear(14, 32); s.pos = nn.Parameter(torch.zeros(1, W, 32))
        layer = nn.TransformerEncoderLayer(32, 4, 64, .1, batch_first=True)
        s.e = nn.TransformerEncoder(layer, 2); s.o = nn.Linear(32, 1)
    def forward(s, x): return s.o(s.e(s.p(x) + s.pos).mean(1)).squeeze(-1)

def fit(net, X, y, Xv, yv, epochs=25):
    opt = torch.optim.Adam(net.parameters(), 3e-3); best, state, bad = 1e9, None, 0
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(X)).split(256):
            opt.zero_grad(); ((net(X[b]) - y[b]/CAP)**2).mean().backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = float(((net(Xv)*CAP - yv)**2).mean())
        if v < best: best, state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else: bad += 1
        if bad == 6: break
    net.load_state_dict(state); return net, best**.5

def mc(net, X, n=50):
    net.train()  # dropout stays on: Monte Carlo dropout
    with torch.no_grad(): p = torch.stack([net(X)*CAP for _ in range(n)]).clamp(0, CAP).numpy()
    return p.mean(0), np.percentile(p, 10, axis=0)

def main():
    tr, te = load("train"), load("test")
    truth = np.loadtxt("data/RUL_FD001.txt")
    val = np.random.permutation(tr.id.unique())[:20]          # split by engine, never by row
    a, v = tr[~tr.id.isin(val)], tr[tr.id.isin(val)]
    stats = (a[SENS].mean(), a[SENS].std())
    X, y, _ = windows(a, stats); Xv, yv, _ = windows(v, stats); Xt, _, ids = windows(te, stats, True)
    yt = np.minimum(truth, CAP)
    rf = RandomForestRegressor(100, min_samples_leaf=5, n_jobs=-1, random_state=42).fit(features(X), y)
    res = {"RandomForest": metrics(rf.predict(features(Xt)), yt)}
    T = torch.tensor; best = None
    for cls in (LSTM, Transformer):
        net, vr = fit(cls(), T(X), T(y), T(Xv), T(yv))
        p, lo = mc(net, T(Xt)); res[cls.__name__] = metrics(p, yt) | {"val_RMSE": round(vr, 2)}
        print(cls.__name__, res[cls.__name__], flush=True)
        if best is None or vr < best[0]: best = (vr, cls.__name__, p, lo)
    slope = features(Xt)[:, -14:][:, SENS.index("s3")]        # HPC outlet temperature trend
    pred = [{"engine": int(i), "rul": int(p), "low": int(l), "true": int(t), "slope": round(float(s), 4)}
            for i, p, l, t, s in zip(ids, best[2], best[3], truth, slope)]
    json.dump({"metrics": res, "model": best[1], "engines": pred}, open("predictions.json", "w"))
    print(best[1], json.dumps(res))
if __name__ == "__main__": main()
