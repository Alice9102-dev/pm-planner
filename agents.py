"""Weeks 5-10: ontology, diagnosis, retrieval, CP-SAT planner, LangGraph coordinator."""
import json, re, os, urllib.request
from typing import TypedDict
from rdflib import Graph, Namespace, Literal, RDF
from rank_bm25 import BM25Okapi
from ortools.sat.python import cp_model
from langgraph.graph import StateGraph, END

M = Namespace("http://example.org/pm#")
def ontology():
    g = Graph(); g.bind("", M)
    def add(s, p, o): g.add((M[s], M[p], M[o] if isinstance(o, str) else Literal(o)))
    add("s3_rising", "indicates", "HPC_Degradation"); add("HPC_Degradation", "affects", "HPC")
    for t, days, cost, skill in [("Borescope",1,4,"Inspector"),("CompressorWash",1,4,"General"),("BladeReplacement",3,26,"Compressor")]:
        g.add((M[t], RDF.type, M.MaintenanceTask)); add(t,"durationDays",days); add(t,"cost",cost); add(t,"requiresSkill",skill)
        add("HPC_Degradation", "addressedBy", t)
    add("BladeReplacement", "requiresPart", "HPCBladeSet")
    add("Borescope","precedes","BladeReplacement"); add("Borescope","precedes","CompressorWash")
    return g
G = ontology()

# Simulated knowledge base: template-written, to be reviewed or replaced by the team
TOPICS = {"Borescope":"borescope inspection of high pressure compressor blades for erosion and tip clearance",
          "CompressorWash":"compressor wash to remove fouling and recover HPC efficiency",
          "BladeReplacement":"HPC blade replacement using a blade set after borescope inspection"}
ASPECTS = ["procedure steps","safety checks","tools required","acceptance limits","technician skill","estimated duration",
           "parts information","simulated case record","common errors","post task verification"]
DOCS = [{"id":f"D{i:03}","task":t,"text":f"HPC degradation: {a} for {d}."}
        for i,(t,d,a) in enumerate([(t,d,a) for t,d in TOPICS.items() for a in ASPECTS], 1)]
tok = lambda s: re.findall(r"[a-z]+", s.lower())

def retrieve(query, task=None, k=5):
    docs = [d for d in DOCS if task in (None, d["task"])]
    scores = BM25Okapi([tok(d["text"]) for d in docs]).get_scores(tok(query))
    return [d | {"score": round(float(s),2)} for s,d in sorted(zip(scores,docs), key=lambda x:-x[0])[:k]]

def diagnose(e):
    low = e["low"]
    urg = "Critical" if low<=30 else "Urgent" if low<=60 else "Planned" if low<=100 else "Routine"
    q = "SELECT ?f ?c WHERE { :s3_rising :indicates ?f . ?f :affects ?c }"
    f, c = next(iter(G.query(q, initNs={"": M})))
    return e | {"urgency":urg, "fault":f.split("#")[1], "component":c.split("#")[1],
                "rule":f"lower-bound RUL {low}; thresholds 30/60/100"}

def explain(e):
    task = "Borescope" if e["urgency"]=="Planned" else "BladeReplacement"
    ev = retrieve(f"HPC degradation {TOPICS[task]} procedure", task)
    ids = ", ".join(d["id"] for d in ev[:2])
    text = f"Engine {e['engine']} is {e['urgency']} (lower-bound RUL {e['low']}). Recommended: {task} [{ids}]."
    if os.getenv("OLLAMA_MODEL"):            # optional local LLM, checked by a citation guardrail
        try:
            body = {"model":os.environ["OLLAMA_MODEL"],"stream":False,"prompt":
                    f"Explain in 2 sentences and cite ids in [ ]. Facts: {text} Evidence: {ev}"}
            out = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate",
                  json.dumps(body).encode(), {"Content-Type":"application/json"}), timeout=60))["response"]
            cited = set(re.findall(r"D\d{3}", out))
            if cited and cited <= {d["id"] for d in ev}: text = out
        except Exception: pass
    return {"text":text, "evidence":ev}

def prop(task, name): return int(G.value(M[task], M[name]))

def solve(engines, res, horizon=30):
    """CP-SAT: a job is inspection followed by the follow-up task, done by one technician."""
    m = cp_model.CpModel(); iv=[]; biv=[]; jobs=[]; obj=[]; parts=[]; cost=[]
    for e in engines:
        if e["urgency"]=="Routine": continue
        tasks = ["Borescope", "CompressorWash" if e["urgency"]=="Planned" else "BladeReplacement"]
        d = sum(prop(t,"durationDays") for t in tasks); c = sum(prop(t,"cost") for t in tasks)
        on = m.new_bool_var(""); s = m.new_int_var(0, horizon-d, ""); late = m.new_int_var(0, horizon, "")
        v=m.new_optional_interval_var(s, d, s+d, on, ""); iv.append(v)
        if "BladeReplacement" in tasks: biv.append(v)
        m.add(late >= s+d-e["low"]).only_enforce_if(on)
        w = {"Critical":10,"Urgent":4,"Planned":1}[e["urgency"]]
        obj += [w*1000*(1-on), w*10*late, w*s]; cost.append(c*on)
        if "BladeReplacement" in tasks: parts.append(on)
        jobs.append((e,on,s,d,late,c,tasks))
    m.add_cumulative(iv, [1]*len(iv), res["technicians"])
    m.add_cumulative(biv, [1]*len(biv), min(res["technicians"], res.get("compressor_techs", res["technicians"])))  # only certified technicians replace blades
    m.add(sum(parts) <= res["blade_sets"]); m.add(sum(cost) <= res["budget"]); m.minimize(sum(obj))
    sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = 10; sv.parameters.random_seed = 42
    sv.solve(m)
    plan = [{"engine":e["engine"],"urgency":e["urgency"],"start":sv.value(s),"days":d,"late":sv.value(late),
             "cost":c,"tasks":t} for e,on,s,d,late,c,t in jobs if sv.value(on)]
    done = {p["engine"] for p in plan}
    return plan, [e["engine"] for e,*_ in jobs if e["engine"] not in done]

def fcfs(engines, res, horizon=30):
    free=[0]*res["technicians"]; parts=res["blade_sets"]; money=res["budget"]; plan=[]; missed=[]
    for e in engines:
        if e["urgency"]=="Routine": continue
        rep = e["urgency"]!="Planned"; d, c = (4,30) if rep else (2,8); s=min(free)
        if s+d>horizon or money<c or (rep and not parts): missed.append(e["engine"]); continue
        free[free.index(s)]+=d; money-=c; parts-=rep
        plan.append({"engine":e["engine"],"start":s,"days":d,"late":max(0,s+d-e["low"]),"cost":c})
    return plan, missed

def check(plan, res, horizon=30):
    bad=[]
    for day in range(horizon):
        if sum(p["start"]<=day<p["start"]+p["days"] for p in plan) > res["technicians"]: bad.append(f"technicians day {day+1}")
    if sum("BladeReplacement" in p["tasks"] for p in plan) > res["blade_sets"]: bad.append("blade sets")
    if sum(p["cost"] for p in plan) > res["budget"]: bad.append("budget")
    return bad

class State(TypedDict, total=False):
    raw: list; res: dict; engines: list; evidence: dict; plan: list; missed: list; violations: list; rounds: int; log: list

def msg(s, a, b, perf, content): return s.get("log",[]) + [{"sender":a,"receiver":b,"performative":perf,"content":content}]
def n_diag(s):
    e=[diagnose(x) for x in s["raw"]]
    return {"engines":e, "log":msg(s,"diagnosis","coordinator","inform",{x["engine"]:x["urgency"] for x in e})}
def n_evid(s):
    ev={x["engine"]:explain(x) for x in s["engines"] if x["urgency"]!="Routine"}
    return {"evidence":ev, "log":msg(s,"evidence","coordinator","inform",f"{len(ev)} explanations")}
def n_plan(s):
    p,missed=solve(s["engines"],s["res"]); r=s.get("rounds",0)+1
    return {"plan":p,"missed":missed,"rounds":r,"log":msg(s,"planning","coordinator","propose",{"round":r,"jobs":len(p)})}
def n_check(s):
    v=check(s["plan"],s["res"])
    note={"violations":v,"unresolved":s["missed"]}
    return {"violations":v,"log":msg(s,"coordinator","planning" if v else "human","reject" if v else "inform",note)}

def build():
    g=StateGraph(State)
    for n,f in [("diagnosis",n_diag),("retrieval",n_evid),("planning",n_plan),("validation",n_check)]: g.add_node(n,f)
    g.set_entry_point("diagnosis"); g.add_edge("diagnosis","retrieval"); g.add_edge("retrieval","planning")
    g.add_edge("planning","validation")
    g.add_conditional_edges("validation", lambda s: "planning" if s["violations"] and s["rounds"]<3 else END)
    return g.compile()

def run(raw, res): return build().invoke({"raw":raw,"res":res})

def load(n=20): return json.load(open(os.path.join(os.path.dirname(__file__),"predictions.json")))["engines"][:n]
