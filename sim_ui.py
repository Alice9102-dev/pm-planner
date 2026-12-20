"""Simulation tab."""
import pandas as pd, streamlit as st, altair as alt
import sim

@st.cache_resource
def fleet(): return sim.prepare()

@st.cache_data
def compare(seeds,ntech,ncomp,lead,stock,version=2):   # raise version to drop results saved by older code
    fleet(); return sim.compare(seeds,ntech=ntech,ncomp=ncomp,lead=lead,stock=stock)

def ui():
    st.write("Engine agents age day by day and technician agents repair them. Four ways of running the workshop are compared on the same 20 engines over 90 days. Costs and prices are assumptions: failure 150k, each day out of service 3k.")
    a,b,c,d=st.columns(4)
    seeds=a.slider("Random starts",3,30,10); ntech=b.slider("Technicians",1,8,3,key="s_t"); ncomp=c.slider("Certified for blades",1,8,1,key="s_c"); lead=d.slider("Part delivery (days)",1,30,10)
    view=st.radio("View",["Compare policies","Ablation","Negotiation transcript","One run"],horizontal=True)
    if view in("Compare policies","Ablation"):
        with st.spinner("Simulating"): df=compare(seeds,ntech,min(ncomp,ntech),lead,4,2)
        df=df.iloc[:4] if view=="Compare policies" else df.iloc[3:]
        st.dataframe(df[["policy","failures","days out of service","repairs","total cost"]].round(1),hide_index=True)
        st.altair_chart(alt.Chart(df).mark_bar().encode(x="policy:N",y=alt.Y("failures:Q",title="failures (average)")),width="stretch")
        st.caption("Values are averages over the random starts. Lower is better." + (" Each row removes one agent skill from the full agent team." if view=="Ablation" else ""))
    else:
        seed=st.number_input("Random start",0,99,0); pol=st.selectbox("Policy",["agents","fcfs","calendar","reactive"])
        fleet(); s=sim.Sim(pol,int(seed),ntech=ntech,ncomp=min(ncomp,ntech),lead=lead); m=s.run()
        if view=="One run":
            st.json(m); st.line_chart(pd.DataFrame(s.series),x="day",y=["out of service","failures"])
        else:
            if pol!="agents": st.info("Only the agent team negotiates."); return
            t=pd.DataFrame(s.transcript,columns=["day","from","to","type","message"]); t=t[t["message"]!=""]
            st.write("Each day the Planning agent proposes an order, the Safety agent may object, and they settle.")
            st.dataframe(t[t["type"]!="accept"] if len(t) else t,hide_index=True)
