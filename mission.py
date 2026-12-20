"""Human-in-the-loop multi-agent inspection.
Short-term memory: LangGraph checkpointer (holds state while waiting for you).
Long-term memory: SQLite (memory.db). RAG: BM25 retrieval. MCP: predict/diagnose tools via an MCP client."""
import asyncio, json, pandas as pd, streamlit as st, os, sqlite3, time, urllib.request
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from mcp import Client
import agents, mcp_server

DB=os.path.join(os.path.dirname(os.path.abspath(__file__)),"memory.db")
def db(sql,args=()):
    con=sqlite3.connect(DB)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS actions(at TEXT,engine INT,mode TEXT,urgency TEXT,rul INT,low INT,human TEXT,actions TEXT,start_day INT,days INT,cost INT,blade_sets INT,status TEXT,reason TEXT)")
        rows=con.execute(sql,args).fetchall()
    con.close(); return rows

def mcp_call(name,args):
    async def go():
        async with Client(mcp_server.mcp) as c:
            return json.loads((await c.call_tool(name,args)).content[0].text)
    return asyncio.run(go())

def say(agent,facts,model):
    """Each agent reports in its own voice if a local model is available."""
    if model:
        try:
            body={"model":model,"stream":False,"prompt":f"You are the {agent} in an aircraft maintenance team. Report these facts in 2 plain sentences. Add nothing.\n{facts}"}
            r=urllib.request.Request("http://localhost:11434/api/generate",json.dumps(body).encode(),{"Content-Type":"application/json"})
            return json.load(urllib.request.urlopen(r,timeout=60))["response"]
        except OSError: pass
    return facts

class S(TypedDict, total=False):
    engine:int; res:dict; model:str; info:dict; ok:bool; why:str; mode:str; auto:bool; planned:dict; job:dict; status:str; log:list

def add(s,agent,facts): return s.get("log",[])+[(agent,say(agent,facts,s.get("model")),facts)]

def monitor(s):
    e=mcp_call("predict_rul",{"engine_id":s["engine"]})
    past=db("SELECT at,status FROM actions WHERE engine=? ORDER BY rowid DESC LIMIT 1",(s["engine"],))
    memo=f"Last record: {past[0][1]} on {past[0][0]}." if past else "No earlier record."
    return {"info":e,"log":add(s,"Monitor agent",f"Engine {s['engine']}: about {e['rul']} cycles left, at least {e['low']}. {memo}")}
def latest():
    return {r[0]:r[1] for r in db("SELECT engine,status FROM actions ORDER BY rowid")}
def diagnosis(s):
    d=mcp_call("diagnose_engine",{"engine_id":s["engine"]})
    return {"info":d,"log":add(s,"Diagnosis agent",f"Urgency {d['urgency']}. Fault {d['fault']} in {d['component']}.")}
def evidence(s):
    x=agents.explain(s["info"]); top=x["evidence"][0]
    return {"why":top["text"],"log":add(s,"Evidence agent",f"Document {top['id']} says: {top['text']}")}
def ask(s):
    if s.get("auto"): return {"ok":True,"log":s["log"]+[("Coordinator","Autonomous mode: approved without asking.","")]}
    ok=interrupt(f"Engine {s['engine']} is {s['info']['urgency']}. Proceed to repair?")   # graph pauses here
    return {"ok":ok,"log":s["log"]+[("You","Approved the repair." if ok else "Declined the repair.","")]}
def planner(s):
    used=db("SELECT COALESCE(SUM(blade_sets),0),COALESCE(SUM(cost),0) FROM actions")[0]
    left=s["res"]|{"blade_sets":max(0,s["res"]["blade_sets"]-used[0]),"budget":max(0,s["res"]["budget"]-used[1])}
    if s.get("auto"): job=s.get("planned") or None   # from one fleet-wide plan
    else:
        plan,_=agents.solve([s["info"]],left); job=plan[0] if plan else None
    facts=(f"Tasks: {', then '.join(job['tasks'])}. Start day {job['start']+1}, {job['days']} days, cost {job['cost']}k." if job
           else f"No plan possible with {left['blade_sets']} blade sets and {left['budget']}k budget left.")
    return {"job":job,"log":add(s,"Planning agent",facts)}
def safety(s):
    j=s["job"]; good=bool(j) and j["late"]==0
    return {"job":j if good else None,"log":add(s,"Safety agent","Plan finishes before the predicted limit." if good else "Plan rejected: not possible in time.")}
def technician(s):
    j=s["job"]
    return {"status":"FIXED: back in service","log":add(s,"Technician agent",f"Done (simulated): {', '.join(j['tasks'])}. Engine signed off.")}
def ground(s):
    if s.get("auto") and s["info"]["low"]>30:
        return {"status":"DEFERRED: can fly, repair waiting","job":None,"log":add(s,"Planning agent","No repair slot or resources. Limit is beyond 30 cycles, so repair is deferred.")}
    return {"status":"NOT USABLE: grounded","job":None,"log":add(s,"Grounding agent",f"Engine {s['engine']} is marked not usable for flight.")}
def clear(s): return {"status":"CLEARED for flight","log":add(s,"Safety agent","Routine condition. No repair needed.")}
def record(s):
    j=s.get("job") or {}; f=s["info"]
    human="auto-approved" if s.get("auto") else ("approved" if s.get("ok") else "declined" if "ok" in s else "not asked")
    db("INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(time.strftime("%Y-%m-%d %H:%M"),s["engine"],
       "autonomous" if s.get("auto") else "manual",f["urgency"],f["rul"],f["low"],human,", ".join(j.get("tasks",[])),
       j["start"]+1 if j else None,j.get("days"),j.get("cost",0),int("BladeReplacement" in j.get("tasks",[])),s["status"],s.get("why","")))
    return {}

def check_all(res):
    """Autonomous run over the fleet: most urgent first, no questions asked."""
    now=latest()
    todo=[agents.diagnose(e) for e in agents.load() if not now.get(e["engine"],"").startswith("FIXED")]
    used=db("SELECT COALESCE(SUM(blade_sets),0),COALESCE(SUM(cost),0) FROM actions")[0]
    left=res|{"blade_sets":max(0,res["blade_sets"]-used[0]),"budget":max(0,res["budget"]-used[1])}
    jobs={j["engine"]:j for j in agents.solve(todo,left)[0]}; graph=build()
    for e in sorted(todo,key=lambda e:e["low"]):
        out=graph.invoke({"engine":e["engine"],"res":res,"auto":True,"planned":jobs.get(e["engine"],{})},
                         {"configurable":{"thread_id":f"auto-{e['engine']}"}})
        yield e, out

def board():
    now=latest(); rows=[]
    for e in map(agents.diagnose,agents.load()):
        st_=now.get(e["engine"],"NOT CHECKED"); fixed=st_.startswith("FIXED")
        rows.append({"engine":e["engine"],"urgency":"-" if fixed else e["urgency"],
                     "cycles left (at least)":"-" if fixed else str(e["low"]),"status":st_})
    return rows

def build():
    g=StateGraph(S)
    for f in (monitor,diagnosis,evidence,ask,planner,safety,technician,ground,clear,record): g.add_node(f.__name__,f)
    g.set_entry_point("monitor"); g.add_edge("monitor","diagnosis")
    g.add_conditional_edges("diagnosis",lambda s:"clear" if s["info"]["urgency"]=="Routine" else "evidence")
    g.add_edge("evidence","ask")
    g.add_conditional_edges("ask",lambda s:"planner" if s["ok"] else "ground")
    g.add_edge("planner","safety")
    g.add_conditional_edges("safety",lambda s:"technician" if s["job"] else "ground")
    for n in ("technician","ground","clear"): g.add_edge(n,"record")
    g.add_edge("record",END)
    return g.compile(checkpointer=MemorySaver())

COLS=["time","engine","mode","urgency","predicted cycles left","lower bound","human decision","work done","start day","days","cost (k$)","blade sets used","final status","evidence used"]
def history(): return pd.DataFrame(db("SELECT * FROM actions"),columns=COLS)

def status_view():
    rows=board(); c=st.columns(5)
    for col,w in zip(c,["FIXED","CLEARED","NOT USABLE","DEFERRED","NOT CHECKED"]): col.metric(w.title(),sum(r["status"].startswith(w) for r in rows))
    st.dataframe(rows,hide_index=True)

def manual_ui(res,model):
    ss=st.session_state
    if "graph" not in ss: ss.graph=build()
    st.write("The agents inspect one engine, report back, and **wait for your decision** before any repair.")
    i=st.number_input("Engine to inspect",1,20,1)
    if st.button("Send the agents to check"):
        ss.cfg={"configurable":{"thread_id":f"{i}-{time.time()}"}}
        ss.graph.invoke({"engine":int(i),"res":res,"model":model},ss.cfg)
    if "cfg" in ss:
        snap=ss.graph.get_state(ss.cfg); v=snap.values
        for agent,text,_ in v.get("log",[]):
            with st.chat_message("user" if agent=="You" else "assistant"):
                st.markdown(f"**{agent}**"); st.write(text)
        if snap.next==("ask",):
            st.warning(f"Engine {v['engine']} is {v['info']['urgency']}. Proceed to repair?")
            a,b=st.columns(2); yes=a.button("Yes, repair it"); no=b.button("No, ground it")
            if yes or no: ss.graph.invoke(Command(resume=yes),ss.cfg); st.rerun()
        elif v.get("status"):
            (st.success if v["status"].startswith(("CLEARED","FIXED")) else st.error)(f"Engine {v['engine']}: {v['status']}")
        if v.get("info"):
            with st.expander("Show the numbers"): st.json(v["info"])
    st.subheader("Fleet status"); status_view()

def auto_ui(res):
    ss=st.session_state
    st.write("The agents check **every engine** with no questions asked, most urgent first, then report what they did. Repairs are simulated.")
    if st.button("Auto: check and fix all engines"):
        bar=st.progress(0.0); report=[]
        for n,(e,out) in enumerate(check_all(res),1):
            did=", ".join(out["job"]["tasks"]) if out.get("job") else "no repair"
            report.append({"engine":e["engine"],"urgency":e["urgency"],"what I did":did,"result":out["status"]}); bar.progress(min(1.0,n/20))
        ss.report=report
    if ss.get("report"): st.subheader("What the agents did"); st.dataframe(ss.report,hide_index=True)
    st.subheader("Fleet status"); status_view()

def report_ui(res):
    ss=st.session_state; h=history()
    st.write("Everything the agents did, ready to download.")
    if h.empty: st.info("Nothing yet. Run a manual or autonomous check first."); return
    a,b,c,d=st.columns(4)
    a.metric("Actions logged",len(h)); b.metric("Repairs completed",int(h["final status"].str.startswith("FIXED").sum()))
    c.metric("Blade sets used",f'{int(h["blade sets used"].sum())} of {res["blade_sets"]}'); d.metric("Cost used (k$)",f'{int(h["cost (k$)"].sum())} of {res["budget"]}')
    st.dataframe(h,hide_index=True)
    st.download_button("Download action log (CSV)",h.to_csv(index=False),"maintenance_actions.csv","text/csv")
    st.download_button("Download fleet status (CSV)",pd.DataFrame(board()).to_csv(index=False),"fleet_status.csv","text/csv")
    if st.button("Clear all records"): db("DELETE FROM actions"); ss.pop("report",None); ss.pop("cfg",None); st.rerun()
