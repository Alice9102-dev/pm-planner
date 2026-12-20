"""Simulation tab."""
import pandas as pd, streamlit as st, altair as alt
import sim

@st.cache_resource
def fleet(): return sim.prepare()

@st.cache_data
def compare(seeds,ntech,ncomp,lead,stock,version=2):   # raise version to drop results saved by older code
    fleet(); return sim.compare(seeds,ntech=ntech,ncomp=ncomp,lead=lead,stock=stock)

def bars(df,col,title,note):
    d=df[["policy",col]].copy(); d["mine"]=d.policy.str.startswith("Agents")
    b=alt.Chart(d).encode(y=alt.Y("policy:N",sort=None,title=None,axis=alt.Axis(labelLimit=230)),x=alt.X(f"{col}:Q",title=None))
    chart=b.mark_bar().encode(color=alt.condition("datum.mine",alt.value("#e4572e"),alt.value("#8da2b5")))+b.mark_text(align="left",dx=4).encode(text=alt.Text(f"{col}:Q",format=".0f"))
    st.altair_chart(chart.properties(title=title,height=34*len(d)+20),width="stretch"); st.caption(note)

def plain(df): 
    t=df.rename(columns={"policy":"Policy","failures":"Failures","days out of service":"Days out of service","repairs":"Repairs","total cost":"Total cost (k$)"})
    return t[["Policy","Failures","Days out of service","Repairs","Total cost (k$)"]].round({"Failures":1,"Days out of service":0,"Repairs":0,"Total cost (k$)":0})

def ui():
    st.info("**What you are looking at:** 20 engines are flown for 90 simulated days and the workshop repairs them using different strategies. Every strategy faces the same engines, repeated from several random starting points. Orange is your agent team. Lower is better on every chart.")
    a,b,c,d=st.columns(4)
    seeds=a.slider("Random starts",3,30,10,help="How many times each strategy is simulated, each from a different starting point"); ntech=b.slider("Technicians",1,8,3,key="s_t"); ncomp=c.slider("Certified for blades",1,8,1,key="s_c",help="Technicians allowed to replace blades"); lead=d.slider("Part delivery (days)",1,30,10)
    view=st.radio("View",["Compare strategies","Remove an agent skill","Negotiation","One run"],horizontal=True)
    if view in("Compare strategies","Remove an agent skill"):
        with st.spinner("Simulating"): df=compare(seeds,ntech,min(ncomp,ntech),lead,4,2)
        if view=="Compare strategies":
            df=df.iloc[:4]; r=df.set_index("policy"); ag=r.loc["Agents (full)"]; fc=r.loc["First come, first served"]; re=r.loc["Reactive (fix after failure)"]
            st.success(f"Over 90 days the agent team averaged **{ag['failures']:.1f} failures**, against {fc['failures']:.1f} for first come first served and {re['failures']:.1f} for fixing after failure. It kept engines on the ground for {ag['days out of service']:.0f} engine-days (first come first served: {fc['days out of service']:.0f}). Lowest total cost: **{r['total cost'].idxmin()}**.")
        else:
            df=df.iloc[3:]; ag=df.iloc[0]
            st.success("Each row removes one skill from the full agent team (the first row). If a bar gets worse, that skill was doing useful work.")
        c1,c2,c3=st.columns(3)
        with c1: bars(df,"failures","Failures","Engines that broke while flying")
        with c2: bars(df,"days out of service","Days out of service","Engine-days stuck on the ground (broken, grounded or in repair), added over all 20 engines")
        with c3: bars(df,"total cost","Total cost (k$)","Repairs + 150k per failure + 3k per day out of service. These prices are assumptions.")
        t=plain(df); st.dataframe(t,hide_index=True)
        with st.expander("Show how much the results vary (average ± one standard deviation)"):
            st.dataframe(pd.DataFrame({"Policy":df.policy,**{n:[f"{m:.1f} ± {s:.1f}" for m,s in zip(df[c],df[c+" sd"])] for n,c in [("Failures","failures"),("Days out of service","days out of service"),("Repairs","repairs"),("Total cost (k$)","total cost")]}}),hide_index=True)
    else:
        seed=st.number_input("Random start",0,99,0); pol=st.selectbox("Strategy",["agents","fcfs","calendar","reactive"],format_func=lambda x:{"agents":"Agent team","fcfs":"First come, first served","calendar":"Fixed calendar","reactive":"Fix after failure"}[x])
        fleet(); s=sim.Sim(pol,int(seed),ntech=ntech,ncomp=min(ncomp,ntech),lead=lead); m=s.run()
        if view=="One run":
            k=st.columns(4); k[0].metric("Failures",int(m["failures"])); k[1].metric("Days out of service",int(m["days out of service"])); k[2].metric("Repairs",int(m["repairs"])); k[3].metric("Total cost (k$)",int(m["total cost"]))
            sr=pd.DataFrame(s.series); st.caption("Engines out of service on each day"); st.line_chart(sr,x="day",y="out of service",height=200); st.caption("Failures so far"); st.line_chart(sr,x="day",y="failures",height=160)
        else:
            if pol!="agents": st.info("Only the agent team negotiates. Pick Agent team above."); return
            talk=[t for t in s.transcript if t[3] in("object","counter")]
            st.write("Each day the Planning agent proposes an order for the repairs. The Safety agent steps in only when a Critical engine would wait behind a less urgent one.")
            if not talk: st.info("No disagreements in this run. Try another random start or fewer certified technicians."); return
            for day,frm,_,typ,msg in talk[:12]:
                with st.chat_message("user" if frm=="Safety agent" else "assistant"): st.markdown(f"**Day {day+1}, {frm}:** {msg}")
            if len(talk)>12: st.caption(f"{len(talk)-12} more exchanges not shown.")
