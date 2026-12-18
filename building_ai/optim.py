"""Constrained NSGA-II at a fixed material context; independent simulator check."""
import numpy as np
import pandas as pd
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from .physics import LOW,HIGH,QUALITY_MIN,accounting,true_strength,FEATURES,NOMINAL
class MixProblem(Problem):
    def __init__(self,suite,context):
        self.suite=suite; self.context=np.asarray(context)
        super().__init__(n_var=5,n_obj=4,n_ieq_constr=1,xl=LOW[:5],xu=HIGH[:5])
    def _evaluate(self,x,out,*args,**kwargs):
        a=np.column_stack([x,np.tile(self.context,(len(x),1))])
        cost=accounting(a); lower,_=self.suite.interval("hybrid",a)
        out["F"]=cost[["co2_kg","energy_kwh","cost_units","clinker_kg"]].to_numpy()
        out["G"]=(QUALITY_MIN-lower)[:,None]
def optimise(suite,context=NOMINAL[5:],seed=42,pop=64,generations=45):
    problem=MixProblem(suite,context)
    res=minimize(problem,NSGA2(pop_size=pop),("n_gen",generations),seed=seed,verbose=False)
    if res.X is None: raise RuntimeError("No model-feasible candidate; no recommendation")
    a=np.column_stack([np.atleast_2d(res.X),np.tile(context,(len(np.atleast_2d(res.X)),1))])
    df=pd.DataFrame(a,columns=FEATURES)
    df=pd.concat([df,accounting(a)],axis=1)
    df["predicted_strength"]=suite.predict("hybrid",a)
    df["lower90"]=suite.interval("hybrid",a)[0]
    df["oracle_strength"]=true_strength(a)
    df["oracle_feasible"]=df.oracle_strength>=QUALITY_MIN
    return df.sort_values("co2_kg").reset_index(drop=True)
def choose_compromise(df):
    obj=df[["co2_kg","energy_kwh","cost_units","clinker_kg"]].to_numpy()
    norm=(obj-obj.min(0))/np.maximum(obj.max(0)-obj.min(0),1e-9)
    return df.iloc[np.argmin(norm.mean(1))]
