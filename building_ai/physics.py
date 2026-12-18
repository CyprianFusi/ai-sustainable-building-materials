"""Synthetic cementitious-product emulator. NOT a real plant or mix-design recipe."""
import numpy as np
import pandas as pd
FEATURES=["binder_fraction","clinker_fraction","water_binder","curing_index","mixing_index","scm_reactivity","aggregate_moisture"]
# dimensionless indices, deliberately fictional ranges; per tonne of dry input basis
LOW=np.array([.16,.48,.38,.15,.15,.65,.01])
HIGH=np.array([.24,.87,.54,.90,.90,1.15,.05])
CONTROL_IDX=[0,1,2,3,4]
QUALITY_MIN=36.
NOMINAL=np.array([.20,.73,.45,.55,.55,.90,.03])
def as_array(x):
    return np.atleast_2d(np.asarray(x,dtype=float))
def physics(x):
    b,c,w,t,m,r,h=as_array(x).T
    effective=w+1.1*(h-.03)
    # effective reactive binder and simplified strength relationship
    q=40*(b/.20)**.45*(c+(1-c)*r)**.8*(.45/effective)**1.25*(.85+.30*t)*(.93+.12*m)
    return q
def true_strength(x):
    b,c,w,t,m,r,h=as_array(x).T
    residual=(3*np.sin(5*(c-.48))*np.cos(3*(r-.65)) + 5*(t-.5)*(r-.9)
              - 100*(h-.03)**2 - 3*(m-.55)**2 + 2*(b-.2)/.04*(t-.5))
    return physics(x)+residual
def accounting(x):
    b,c,w,t,m,r,h=as_array(x).T
    clinker=1000*b*c; scm=1000*b*(1-c); agg=1000*(1-b); water=1000*b*w
    energy=0.80*clinker+0.12*scm+10+42*t+15*m+100*h
    co2=.76*clinker+.06*scm+.006*agg+.22*(10+42*t+15*m+100*h)
    cost=.115*clinker+.045*scm+.018*agg+.001*water+.08*(10+42*t+15*m+100*h)
    return pd.DataFrame(dict(clinker_kg=clinker,scm_kg=scm,aggregate_kg=agg,water_kg=water,
                             dry_mass_kg=clinker+scm+agg,energy_kwh=energy,co2_kg=co2,cost_units=cost))
def generate(n,seed,split,shift=False):
    rng=np.random.default_rng(seed)
    x=rng.uniform(LOW,HIGH,(n,len(FEATURES)))
    if shift:
        x[:,5]=rng.uniform(.43,.72,n); x[:,6]=rng.uniform(.045,.073,n)
    y=true_strength(x)+rng.normal(0,1.1 if not shift else 1.6,n)
    df=pd.DataFrame(x,columns=FEATURES)
    df.insert(0,"case_id",[f"{split}-{i:05d}" for i in range(n)])
    df["strength_mpa"]=y
    return pd.concat([df,accounting(x)],axis=1)
def splits(seed):
    return {k:generate(n,seed+i,k,k=="shift") for i,(k,n) in enumerate(
        [("train",2400),("cal",500),("test",600),("shift",600)])}
