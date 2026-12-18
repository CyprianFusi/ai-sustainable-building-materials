from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from building_ai.physics import FEATURES,LOW,HIGH,NOMINAL,accounting,QUALITY_MIN
from building_ai.optim import optimise,choose_compromise
from building_ai.control import simulate
from building_ai.explain import shapley
ROOT=Path(__file__).parent
st.set_page_config(page_title="Sustainable Materials Research Twin",layout="wide")
st.title("Sustainable Building Materials · Research Digital Twin")
st.warning("Fictional simulator only. Values are not validated mix designs, plant settings, emissions factors or industrial control instructions.")
@st.cache_resource
def model(seed): return joblib.load(ROOT/f"results/seed_{seed}/model.joblib")
@st.cache_data
def table(seed,name): return pd.read_csv(ROOT/f"results/seed_{seed}/{name}.csv")
seed=st.sidebar.selectbox("Experiment seed",[42,73])
m=model(seed)
page=st.sidebar.radio("Workspace",["Process model","Multi-objective optimisation","Closed-loop control","Scientific benchmark","Methods & limitations"])
if page=="Process model":
    st.subheader("Synthetic model inputs")
    x=np.array([st.slider(f.replace("_"," "),float(LOW[i]),float(HIGH[i]),float(NOMINAL[i]),step=.001 if i==6 else .01)
                for i,f in enumerate(FEATURES)])
    k=accounting(x).iloc[0]; p=m.predict("hybrid",x)[0]; lo,hi=m.interval("hybrid",x)
    a,b,c,d=st.columns(4)
    a.metric("Quality estimate",f"{p:.1f} MPa"); b.metric("Energy",f"{k.energy_kwh:.1f} kWh/t")
    c.metric("CO₂",f"{k.co2_kg:.1f} kg/t"); d.metric("Cost",f"{k.cost_units:.1f} units/t")
    st.write(f"90% split-conformal interval (ordinary-distribution calibration): {lo[0]:.2f} to {hi[0]:.2f} MPa.")
    st.dataframe(pd.DataFrame([{"model":n,"prediction":m.predict(n,x)[0]} for n in m.names]),hide_index=True)
    st.dataframe(k.to_frame("per dry tonne"))
    if st.button("Explain hybrid prediction"):
        bg=table(seed,"train")[FEATURES].iloc[:12].to_numpy()
        r=shapley(m,x,bg)
        st.write(f"Background mean: {r['base']:.2f}; prediction: {r['prediction']:.2f} MPa")
        st.bar_chart(pd.Series(r["contributions"],name="Shapley contribution"))
        st.caption("Exact interventional Shapley values for the 12-row empirical background; not causal attribution.")
elif page=="Multi-objective optimisation":
    st.subheader("Pareto exploration")
    contexts=["nominal","moderate","shift"]
    context=st.selectbox("Recorded raw-material context",contexts)
    df=table(seed,"pareto"); df=df[df.context==context]
    if st.checkbox("Compute a new candidate set"):
        r=st.slider("Reactivity",.43,1.15,.9)
        h=st.slider("Moisture",.01,.073,.03,step=.001)
        if st.button("Run NSGA-II"):
            try: st.session_state["custom_pareto"]=optimise(m,[r,h],seed).to_dict("records")
            except RuntimeError as e: st.error(str(e)); st.session_state.pop("custom_pareto",None)
        if "custom_pareto" in st.session_state: df=pd.DataFrame(st.session_state["custom_pareto"])
        else: df=pd.DataFrame()
    if not df.empty:
        st.scatter_chart(df,x="co2_kg",y="energy_kwh",color="oracle_feasible")
        st.write("Model-feasible candidates:",len(df))
        st.write("Synthetic oracle feasibility:",float(df.oracle_feasible.mean()))
        st.write("Equal-normalised-weight compromise (not a plant recommendation)")
        st.dataframe(choose_compromise(df).to_frame("value"))
        st.dataframe(df,hide_index=True)
        st.download_button("Export candidates",df.to_csv(index=False),"pareto_candidates.csv")
    else: st.info("No displayed candidates. Run optimisation or select a recorded context.")
elif page=="Closed-loop control":
    st.subheader("Disturbance rejection")
    scenario=st.number_input("Disturbance seed",min_value=0,max_value=99999,value=seed+100,step=1)
    n=st.slider("Batch steps",55,120,72)
    if st.button("Simulate controllers"):
        st.session_state["control"]=pd.concat([simulate(m,p,int(scenario),n) for p in ("fixed","pi","mpc")]).to_dict("records")
    df=pd.DataFrame(st.session_state["control"]) if "control" in st.session_state else table(seed,"control_trajectories")
    df=df[df.seed==df.seed.iloc[0]]
    st.line_chart(df.pivot(index="step",columns="policy",values="state"))
    st.line_chart(df.pivot(index="step",columns="policy",values="co2_kg"))
    st.line_chart(df.pivot(index="step",columns="policy",values="clinker_fraction"))
    st.dataframe(df.groupby("policy").apply(lambda g: pd.Series({"tracking RMSE":np.sqrt(np.mean((g.state-g.target)**2)),
                   "quality violations":(g.state<QUALITY_MIN).mean(),"mean energy":g.energy_kwh.mean(),"mean CO2":g.co2_kg.mean()}),include_groups=False))
    st.caption("The simulated state is a quality proxy, not a real-time measurement of cured material strength.")
elif page=="Scientific benchmark":
    st.subheader("Held-out experiments")
    for fname in ("prediction_all","optimisation_all","control_all"):
        st.write(fname.replace("_"," ").title())
        st.dataframe(pd.read_csv(ROOT/f"results/{fname}.csv"),hide_index=True)
    for f in ("prediction.png","pareto.png","control.png"): st.image(str(ROOT/f"results/seed_{seed}/{f}"))
else:
    st.markdown((ROOT/"docs/METHODS.md").read_text())
    st.markdown((ROOT/"docs/LIMITATIONS.md").read_text())
