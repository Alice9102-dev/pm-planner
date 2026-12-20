"""Agent-based simulation: engine agents age daily, technician agents repair, four policies compared."""
import random, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from data import load, windows, features, SENS, W

JOBS={"wash":(2,8,0,0),"replace":(4,30,1,1),"emergency":(6,60,1,1)}   # days, cost k$, needs compressor tech, needs part
FAIL_COST, OUT_DAY_COST, GROUND_AT = 150, 3, 12
_P=None
def prepare():
    """Random Forest trained on 80 engines; 20 held-out engines are the simulated fleet."""
    global _P
    if _P: return _P
    tr=load("train"); hold=np.random.RandomState(1).permutation(tr.id.unique())[:20]
    a=tr[~tr.id.isin(hold)]; stats=(a[SENS].mean(),a[SENS].std()); X,y,_=windows(a,stats)
    rf=RandomForestRegressor(100,min_samples_leaf=5,n_jobs=-1,random_state=1).fit(features(X),y); H=[]
    for i in hold:
        g=tr[tr.id==i]; F=features(windows(g,stats)[0]); T=np.stack([t.predict(F) for t in rf.estimators_])
        H.append({"life":len(g),"mean":T.mean(0),"low":np.percentile(T,10,axis=0)})
    _P=H; return H

class Sim:
    def __init__(s,policy,seed,days=90,ntech=3,ncomp=1,stock=4,lead=10,budget=200,use_low=True,ground=True,negotiate=True):
        s.__dict__.update(locals()); s.H=prepare(); s.R=random.Random(seed); s.money=budget; s.arr=[]; s.transcript=[]
        s.m={"failures":0,"days out of service":0,"repairs":0,"repair cost":0}; s.series=[]
        s.E=[{"i":i,"h":i,"c":max(30,s.H[i]["life"]-s.R.randint(15,140)),"st":"fly","job":None,"since":-3*i,"flag":None} for i in range(20)]
        s.T=[{"comp":k<ncomp,"free":0,"eng":None} for k in range(ntech)]
    def est(s,e,use_low=None):
        k="low" if (s.use_low if use_low is None else use_low) else "mean"; return s.H[e["h"]][k][e["c"]-30]
    def kind(s,e): return "emergency" if e["st"]=="need" else "replace" if s.est(e)<=60 else "wash"
    def assign(s,e,kind,d):
        days,cost,comp,part=JOBS[kind]
        if (s.money<cost and kind!="emergency") or (part and s.stock<1): return False
        free=[t for t in s.T if t["eng"] is None and (t["comp"] or not comp)]
        if not free: return False
        t=min(free,key=lambda t:t["comp"])        # keep certified technicians free for the work that needs them
        t.update(eng=e["i"],free=d+days); e["st"]="job"; e["job"]=kind; s.money-=cost; s.m["repair cost"]+=cost
        if part: s.stock-=1; s.arr.append(d+s.lead)
        return True
    def candidates(s,d):
        need=[e for e in s.E if e["st"]=="need"]; others=[e for e in s.E if e["st"] in("fly","ground")]
        if s.policy=="reactive": return need
        if s.policy=="calendar": return need+[e for e in others if d-e["since"]>=60]
        c=[e for e in others if s.est(e)<=100]
        if s.policy=="fcfs":
            for e in c: e["flag"]=e["flag"] if e["flag"] is not None else d
            return need+sorted(c,key=lambda e:(e["flag"],e["i"]))
        c=sorted(c,key=lambda e:(JOBS[s.kind(e)][0],e["i"]))       # planning agent: shortest job first (cheap and fast)
        if s.negotiate:
            order=need+c; crit=[e for e in c if s.est(e)<=30]; bad=None
            for e in c:
                if s.kind(e)=="replace" and s.est(e)>30 and any(s.kind(x)=="replace" and c.index(x)>c.index(e) for x in crit):
                    bad=e; break
            s.transcript.append((d,"Planning agent","Safety agent","propose","order: "+", ".join(f"E{e['i']+1}" for e in order[:6])))
            if bad:
                x=next(x for x in crit if c.index(x)>c.index(bad))
                s.transcript.append((d,"Safety agent","Planning agent","object",f"E{x['i']+1} is Critical ({s.est(x):.0f} cycles) but E{bad['i']+1} ({s.est(bad):.0f}) is ahead of it for the same blade set and technician"))
                c=sorted(c,key=lambda e:(s.est(e)>30,JOBS[s.kind(e)][0],e["i"]))
                s.transcript.append((d,"Planning agent","Safety agent","counter","Critical engines first, then shortest job"))
                s.transcript.append((d,"Safety agent","Planning agent","accept",""))
            else: s.transcript.append((d,"Safety agent","Planning agent","accept",""))
            return need+c
        return need+c
    def run(s):
        for d in range(s.days):
            if d and d%30==0: s.money=s.budget
            s.stock+=sum(a==d for a in s.arr); s.arr=[a for a in s.arr if a>d]
            for t in s.T:
                if t["eng"] is not None and t["free"]<=d:
                    e=s.E[t["eng"]]
                    if e["job"]=="wash": e["c"]=max(30,e["c"]-30)
                    else: e["h"]=s.R.randrange(20); e["c"]=30
                    e.update(st="fly",job=None,since=d,flag=None); t["eng"]=None; s.m["repairs"]+=1
            for e in s.E:
                if e["st"]=="fly":
                    e["c"]+=1
                    if e["c"]>=s.H[e["h"]]["life"]: e["st"]="need"; s.m["failures"]+=1
            for e in s.candidates(d): s.assign(e,s.kind(e) if s.policy!="calendar" or e["st"]=="need" else "replace",d)
            if s.policy=="agents" and s.ground:
                for e in s.E:
                    if e["st"]=="fly" and s.est(e)<=GROUND_AT: e["st"]="ground"
            s.m["days out of service"]+=sum(e["st"] in("need","ground","job") for e in s.E)
            s.series.append({"day":d+1,"out of service":sum(e["st"] in("need","ground","job") for e in s.E),"failures":s.m["failures"]})
        m=s.m; m["total cost"]=m["repair cost"]+m["failures"]*FAIL_COST+m["days out of service"]*OUT_DAY_COST; return m

def compare(seeds=20,**kw):
    pols={"Reactive (fix after failure)":dict(policy="reactive"),"Fixed calendar":dict(policy="calendar"),
          "First come, first served":dict(policy="fcfs"),"Agents (full)":dict(policy="agents"),
          "Agents without lower bound":dict(policy="agents",use_low=False),"Agents without safety grounding":dict(policy="agents",ground=False),
          "Agents without negotiation":dict(policy="agents",negotiate=False)}
    rows=[]
    for name,p in pols.items():
        df=pd.DataFrame([Sim(seed=k,**p,**kw).run() for k in range(seeds)])
        rows.append({"policy":name,**{f"{c}":f"{df[c].mean():.1f} ± {df[c].std():.1f}" for c in ["failures","days out of service","repairs","total cost"]},"_cost":df["total cost"].mean(),"_fail":df.failures.mean()})
    return pd.DataFrame(rows)
if __name__=="__main__":
    r=compare(); print(r.drop(columns=["_cost","_fail"]).to_string(index=False))
