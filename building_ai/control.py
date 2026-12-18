"""Synthetic discrete-time quality proxy; no real-time strength sensor or plant interface."""
import numpy as np
import pandas as pd
from .physics import NOMINAL,LOW,HIGH,accounting,true_strength,QUALITY_MIN
TARGET=40.
ALPHA=.38
def disturbance(seed,n=72):
    rng=np.random.default_rng(seed); t=np.arange(n)
    r=.96-.24*(t>=20)+.19*(t>=48)+rng.normal(0,.025,n)
    h=.028+.016*(t>=20)-.011*(t>=48)+rng.normal(0,.002,n)
    return np.column_stack([r,h]),rng.normal(0,.28,n)
def simulate(suite,policy,seed,n=72):
    context,noise=disturbance(seed,n)
    state=40.; previous=NOMINAL.copy(); integral=0.; bias=0.; records=[]
    for i,(r,h) in enumerate(context):
        now=np.array([r,h]); base=NOMINAL.copy(); base[5:]=now
        if policy=="fixed": action=base
        elif policy=="pi":
            err=TARGET-state; integral=np.clip(integral+err,-14,14)
            action=base.copy(); action[1]=np.clip(previous[1]+.012*err+.0015*integral,LOW[1],HIGH[1])
            action[3]=np.clip(previous[3]+.016*err+.002*integral,LOW[3],HIGH[3])
        elif policy=="mpc":
            # Discrete receding horizon: enumerate constant move candidates, evaluate 4-step predictions.
            cs=np.unique(np.clip(previous[1]+np.linspace(-.12,.12,13),LOW[1],HIGH[1]))
            ts=np.unique(np.clip(previous[3]+np.linspace(-.18,.18,7),LOW[3],HIGH[3]))
            cand=np.tile(base,(len(cs)*len(ts),1)); cand[:,1]=np.repeat(cs,len(ts)); cand[:,3]=np.tile(ts,len(cs))
            equilibrium=suite.predict("hybrid",cand)+bias
            pred=np.repeat(state,len(cand)); objective=np.zeros(len(cand)); acc=accounting(cand)
            for step in range(4):
                pred=(1-ALPHA)*pred+ALPHA*equilibrium
                objective+=(pred-TARGET)**2+15*np.maximum(QUALITY_MIN-pred,0)**2+.018*acc.energy_kwh.to_numpy()+.016*acc.co2_kg.to_numpy()
            objective+=9*(cand[:,1]-previous[1])**2+3*(cand[:,3]-previous[3])**2
            action=cand[np.argmin(objective)]
        else: raise ValueError(policy)
        # Same clinker/curing hardware rate bounds for all policies.
        action[1]=np.clip(action[1],previous[1]-.12,previous[1]+.12)
        action[3]=np.clip(action[3],previous[3]-.18,previous[3]+.18)
        pred=(1-ALPHA)*state+ALPHA*float(suite.predict("hybrid",action)[0])
        new=(1-ALPHA)*state+ALPHA*float(true_strength(action)[0])+noise[i]
        if policy=="mpc": bias=np.clip(.8*bias+.2*(new-pred)/ALPHA,-6,6)
        a=accounting(action).iloc[0]
        records.append(dict(step=i,policy=policy,seed=seed,state=new,target=TARGET,reactivity=r,moisture=h,
                            clinker_fraction=action[1],curing_index=action[3],energy_kwh=a.energy_kwh,
                            co2_kg=a.co2_kg,cost_units=a.cost_units,clinker_kg=a.clinker_kg))
        state=new; previous=action
    return pd.DataFrame(records)
