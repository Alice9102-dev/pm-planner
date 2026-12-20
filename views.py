"""Visual views of the pipeline."""
import time, pandas as pd, streamlit as st
from agents import build, load, G, M, fcfs
from data import load as cmapss

NODES=["diagnosis","retrieval","planning","validation"]
def graph(active=None, done=()):
    def n(k,label):
        c="#ffb347" if k==active else "#9fd8a8" if k in done else "#e8eef4"
        return f'{k} [label="{label}",fillcolor="{c}"];'
    return ('digraph{rankdir=LR;node[shape=box,style="rounded,filled",fontcolor=black];'
      +n("data","NASA FD001\\nsensors")+n("model","Saved RUL\\npredictions")+n("diagnosis","Diagnosis agent\\nrules + SPARQL")
      +n("retrieval","Evidence agent\\nBM25 + LLM")+n("planning","Planning agent\\nCP-SAT")+n("validation","Coordinator\\nchecks limits")+n("human","Human\\napproval")
      +'data->model->diagnosis->retrieval->planning->validation->human;validation->planning[label="reject",style=dashed];}')

def flow(res):
    st.caption("Runs the real LangGraph pipeline and pauses after each agent. RUL predictions were computed earlier by models.py.")
    delay=st.slider("Seconds per step",0.0,3.0,1.0)
    box=st.empty(); box.graphviz_chart(graph())
    if st.button("Run the pipeline"):
        done=["data","model"]; t=time.time()
        for step in build().stream({"raw":load(),"res":res},stream_mode="updates"):
            for node,out in step.items():
                box.graphviz_chart(graph(node,done))
                m=out["log"][-1]
                with st.expander(f'{node}: {m["sender"]} → {m["receiver"]} ({m["performative"]}), {time.time()-t:.1f}s',expanded=True):
                    st.json({k:v for k,v in out.items() if k!="log"},expanded=False); st.write(m["content"])
                done.append(node); time.sleep(delay)
        box.graphviz_chart(graph("human",done))

def journey(out):
    i=st.selectbox("Follow engine",[e["engine"] for e in out["engines"]])
    e=next(x for x in out["engines"] if x["engine"]==i)
    st.subheader("1. Sensor readings")
    d=cmapss("test"); d=d[d.id==i].set_index("cycle")
    for col,(s,name) in zip(st.columns(3),[("s3","HPC outlet temperature"),("s11","HPC static pressure"),("s12","Fuel flow ratio")]):
        col.caption(f"{name} ({s})"); col.line_chart(d[s],height=200)
    st.subheader("2. Prediction")
    a,b=st.columns(2); a.metric("Remaining cycles",e["rul"]); b.metric("Lower bound",e["low"])
    st.subheader("3. Urgency rule"); st.info(f'{e["rule"]} → {e["urgency"]}')
    st.subheader("4. Ontology query")
    q=f"SELECT ?task ?days ?cost WHERE {{ :{e['fault']} :addressedBy ?task . ?task :durationDays ?days ; :cost ?cost }}"
    st.code(q,language="sparql")
    st.table(pd.DataFrame([{"task":str(r[0]).split("#")[1],"days":int(r[1]),"cost":int(r[2])} for r in G.query(q,initNs={"":M})]))
    st.subheader("5. Evidence")
    if i in out["evidence"]:
        st.write(out["evidence"][i]["text"]); st.bar_chart(pd.DataFrame(out["evidence"][i]["evidence"]),x="id",y="score")
    else: st.write("Routine engine, so no evidence is retrieved.")
    st.subheader("6. Schedule")
    job=next((p for p in out["plan"] if p["engine"]==i),None)
    st.write(job or ("Not scheduled: resources ran out." if i in out["missed"] else "No job needed."))

def analysis(out,res,info):
    import altair as alt, json
    from agents import solve
    view=st.radio("View",["Fleet health","Model accuracy","Schedule vs first come","What-if resources","Follow one engine"],horizontal=True)
    df=pd.DataFrame(out["engines"])
    if view=="Fleet health":
        st.bar_chart(df.urgency.value_counts())
        st.altair_chart(alt.Chart(df).mark_bar().encode(x="engine:N",y=alt.Y("low:Q",title="cycles left (lower bound)"),color="urgency:N",tooltip=["engine","rul","low","urgency"]),width="stretch")
    elif view=="Model accuracy":
        st.table(pd.DataFrame(info["metrics"]).T); e=pd.DataFrame(info["engines"]); e["true"]=e["true"].clip(upper=125)
        st.caption(f"Predicted against true remaining life for all 100 test engines ({info['model']}). Points on the line are perfect.")
        st.altair_chart(alt.Chart(e).mark_circle().encode(x="true:Q",y="rul:Q")+alt.Chart(pd.DataFrame({"x":[0,125],"y":[0,125]})).mark_line(color="gray").encode(x="x",y="y"),width="stretch")
    elif view=="Schedule vs first come":
        p=pd.DataFrame(out["plan"])
        if len(p):
            p["from"],p["to"]=p.start+1,p.start+p.days+1
            st.altair_chart(alt.Chart(p).mark_bar().encode(x="from:Q",x2="to",y="engine:N",color="urgency",tooltip=["engine","from","late"]),width="stretch")
        base=fcfs(out["engines"],res)
        st.table(pd.DataFrame([{"method":n,"jobs":len(a),"unmet":len(b),"critical or urgent unmet":sum(next(x["urgency"] for x in out["engines"] if x["engine"]==i) in("Critical","Urgent") for i in b)}
                 for n,(a,b) in {"Planning agent (CP-SAT)":(out["plan"],out["missed"]),"First come, first served":base}.items()]))
    elif view=="What-if resources":
        st.caption("Unscheduled engines as technicians change, other limits as in the sidebar.")
        if st.button("Run the sweep"):
            r=[{"technicians":t,"unscheduled":len(solve(out["engines"],res|{"technicians":t})[1])} for t in range(1,7)]
            st.line_chart(pd.DataFrame(r),x="technicians",y="unscheduled")
    else: journey(out)
