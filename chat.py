"""Chat with the project: a local LLM (Ollama) chooses tools; every call is shown."""
import json, urllib.request, streamlit as st
import agents

def tools(out,res):
    def engine_status(engine_id):
        return next((e for e in out["engines"] if e["engine"]==int(engine_id)),{"error":"only engines 1-20"})
    def list_engines(urgency):
        return [e["engine"] for e in out["engines"] if e["urgency"].lower()==str(urgency).lower()]
    def search_docs(query): return agents.retrieve(str(query))
    def plan(technicians=None,blade_sets=None,budget=None):
        new=res|{k:int(v) for k,v in dict(technicians=technicians,blade_sets=blade_sets,budget=budget).items() if v is not None}
        p,missed=agents.solve(out["engines"],new); return {"resources":new,"jobs":p,"unscheduled":missed}
    def engine_history(engine_id):
        import mission; h=mission.history(); return h[h["engine"]==int(engine_id)].fillna("").to_dict("records")
    return {f.__name__:f for f in (engine_status,list_engines,search_docs,plan,engine_history)}

def spec(name,desc,props,req):
    return {"type":"function","function":{"name":name,"description":desc,"parameters":{"type":"object","properties":{k:{"type":t} for k,t in props.items()},"required":req}}}
SPECS=[spec("engine_status","RUL, urgency and rule for one engine",{"engine_id":"integer"},["engine_id"]),
 spec("list_engines","Engine ids with urgency Critical, Urgent, Planned or Routine",{"urgency":"string"},["urgency"]),
 spec("search_docs","Search maintenance documents",{"query":"string"},["query"]),
 spec("engine_history","What the agents did to an engine and why (evidence used)",{"engine_id":"integer"},["engine_id"]),
 spec("plan","Build a 30 day schedule, optionally with changed resources (what-if)",{"technicians":"integer","blade_sets":"integer","budget":"integer"},[])]

def ollama(model,messages):
    body=json.dumps({"model":model,"messages":messages,"tools":SPECS,"stream":False,"options":{"temperature":0}}).encode()
    r=urllib.request.Request("http://localhost:11434/api/chat",body,{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=180))["message"]

def answer(question,history,model,fn,llm=ollama):
    msgs=[{"role":"system","content":"You are a maintenance planning assistant. Use tools for every fact and number. If tools do not give it, say you do not know."}]
    msgs+=history+[{"role":"user","content":question}]; trace=[]
    for _ in range(5):
        m=llm(model,msgs); msgs.append(m)
        if not m.get("tool_calls"): return m["content"],trace
        for c in m["tool_calls"]:
            name,args=c["function"]["name"],c["function"]["arguments"]
            try: result=fn[name](**args)
            except Exception as e: result={"error":str(e)}
            trace.append({"tool":name,"arguments":args,"result":result})
            msgs.append({"role":"tool","tool_name":name,"content":json.dumps(result)})
    return "Stopped after 5 tool rounds.",trace

def show(trace):
    for t in trace:
        with st.expander(f'Tool call: {t["tool"]}({t["arguments"]})'): st.json(t["result"])

def ui(out,res,model):
    st.caption("Try: Which engines are critical? Why did you fix engine 3? What if we had only 1 technician?")
    log=st.session_state.setdefault("chat",[])
    for m in log:
        with st.chat_message(m["role"]): show(m.get("trace",[])); st.write(m["content"])
    q=st.chat_input("Ask about the fleet")
    if q:
        with st.chat_message("user"): st.write(q)
        try:
            with st.spinner("The local model is thinking"):
                text,trace=answer(q,[{"role":m["role"],"content":m["content"]} for m in log],model,tools(out,res))
        except OSError as e:
            st.error(f"Could not reach Ollama with model '{model}'. Start Ollama and run: ollama pull {model}  ({e})"); return
        log+=[{"role":"user","content":q},{"role":"assistant","content":text,"trace":trace}]
        with st.chat_message("assistant"): show(trace); st.write(text)
