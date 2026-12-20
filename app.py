"""Predictive Maintenance Planner.  streamlit run app.py"""
import json, streamlit as st
import chat, mission, sim_ui
from agents import run, load
from views import flow, analysis, graph
st.set_page_config("Predictive Maintenance Planner",layout="wide"); st.title("Predictive Maintenance Planner")
sb=st.sidebar; sb.header("Resources (30 days)")
res={"technicians":sb.slider("Technicians",1,8,3),"blade_sets":sb.slider("HPC blade sets",0,15,4),"budget":sb.slider("Budget (thousand $)",0,600,200,10),"compressor_techs":sb.slider("Technicians certified for blade work",1,8,3)}
import llmio
llm=sb.toggle("Agents speak with the language model",False); model=sb.text_input("Model",llmio.default_model()); sb.caption(f"Using: {llmio.provider()}")
info=json.load(open("predictions.json"))
@st.cache_data
def plan_for(r): return run(load(),dict(r))
out=plan_for(tuple(res.items()))
t1,t2,t3,t7,t4,t5,t6=st.tabs(["Manual check","Autonomous check","Report","Simulation","Analysis","Ask the assistant","How it works"])
with t1: mission.manual_ui(res,model if llm else None)
with t2: mission.auto_ui(res)
with t3: mission.report_ui(res)
with t7: sim_ui.ui()
with t4: analysis(out,res,info)
with t5: chat.ui(out,res,model)
with t6:
    st.graphviz_chart(graph()); st.caption("Predictions come from models.py (trained on NASA FD001). The rest runs live.")
    with st.expander("Watch the pipeline step by step"): flow(res)
