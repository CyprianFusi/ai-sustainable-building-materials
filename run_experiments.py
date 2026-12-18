import argparse,json,platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from building_ai.physics import splits,FEATURES,NOMINAL,accounting,true_strength,QUALITY_MIN
from building_ai.models import ModelSuite
from building_ai.optim import optimise,choose_compromise
from building_ai.control import simulate
from building_ai.explain import shapley

def run(seed,out):
    out.mkdir(parents=True,exist_ok=True)
    d=splits(seed); m=ModelSuite(seed).fit(d["train"],d["cal"])
    joblib.dump(m,out/"model.joblib",compress=3)
    for k,v in d.items(): v.to_csv(out/f"{k}.csv",index=False)
    metrics=[]; preds=[]
    for split in ("test","shift"):
        frame=d[split]; x=frame[FEATURES].to_numpy(); y=frame.strength_mpa.to_numpy()
        for name in m.names:
            p=m.predict(name,x); lo,hi=m.interval(name,x)
            metrics.append(dict(seed=seed,split=split,model=name,rmse=np.sqrt(np.mean((p-y)**2)),
                mae=np.mean(abs(p-y)),bias=np.mean(p-y),coverage=np.mean((y>=lo)&(y<=hi)),mean_width=np.mean(hi-lo)))
            preds.append(pd.DataFrame(dict(case_id=frame.case_id,split=split,model=name,actual=y,predicted=p,lower=lo,upper=hi)))
    metrics=pd.DataFrame(metrics); metrics.to_csv(out/"prediction_metrics.csv",index=False)
    pd.concat(preds).to_csv(out/"predictions.csv",index=False)
    # fixed nominal, moderate stress, severe OOD material properties. Same constraints for each.
    search=[]; summary=[]
    for label,context in [("nominal",NOMINAL[5:]),("moderate",np.array([.73,.044])),("shift",np.array([.55,.060]))]:
        base=NOMINAL.copy(); base[5:]=context
        b=accounting(base).iloc[0].to_dict(); b.update(oracle_strength=float(true_strength(base)[0]))
        try:
            df=optimise(m,context,seed); df.insert(0,"context",label); search.append(df)
            row=choose_compromise(df).to_dict()
            summary.append(dict(seed=seed,context=label,candidates=len(df),oracle_feasible_rate=df.oracle_feasible.mean(),
                **{f"base_{k}":v for k,v in b.items()},**{f"chosen_{k}":v for k,v in row.items() if k!="context"}))
        except RuntimeError:
            summary.append(dict(seed=seed,context=label,candidates=0,oracle_feasible_rate=np.nan,**{f"base_{k}":v for k,v in b.items()}))
    pareto=pd.concat(search) if search else pd.DataFrame(); pareto.to_csv(out/"pareto.csv",index=False)
    summary=pd.DataFrame(summary); summary.to_csv(out/"optimisation_summary.csv",index=False)
    controls=pd.concat([simulate(m,p,seed+offset) for offset in (100,101,102) for p in ("fixed","pi","mpc")],ignore_index=True)
    controls.to_csv(out/"control_trajectories.csv",index=False)
    rows=[]
    for (s,p),g in controls.groupby(["seed","policy"]):
        rows.append(dict(seed=seed,scenario_seed=s,policy=p,tracking_rmse=np.sqrt(np.mean((g.state-g.target)**2)),
                         quality_violation_rate=(g.state<QUALITY_MIN).mean(),mean_energy=g.energy_kwh.mean(),
                         mean_co2=g.co2_kg.mean(),mean_cost=g.cost_units.mean(),mean_clinker=g.clinker_kg.mean()))
    ctrl=pd.DataFrame(rows); ctrl.to_csv(out/"control_metrics.csv",index=False)
    explain=shapley(m,d["test"][FEATURES].iloc[0].to_numpy(),d["train"][FEATURES].iloc[:12].to_numpy())
    (out/"shapley_example.json").write_text(json.dumps(explain,indent=2))
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    metrics.pivot(index="model",columns="split",values="rmse").plot.bar(ax=ax)
    ax.set(ylabel="RMSE (synthetic MPa)",title="Held-out prediction error"); fig.savefig(out/"prediction.png",dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for label,g in pareto.groupby("context"):
        ax.scatter(g.co2_kg,g.energy_kwh,label=label,s=17)
    ax.set(xlabel="Synthetic CO2 kg / dry tonne",ylabel="Synthetic kWh / dry tonne",title="Model-feasible multi-objective candidates"); ax.legend(); fig.savefig(out/"pareto.png",dpi=130); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
    trace=controls[controls.seed==seed+100]
    for label,g in trace.groupby("policy"):
        axes[0].plot(g.step,g.state,label=label); axes[1].plot(g.step,g.co2_kg,label=label)
    axes[0].axhline(40,ls="--",color="gray"); axes[0].axhline(36,ls=":",color="red")
    axes[0].set(ylabel="Quality proxy (MPa)",title="Matched disturbance scenarios"); axes[1].set(ylabel="Synthetic kg CO2 / t",xlabel="Discrete batch index")
    axes[0].legend(); fig.savefig(out/"control.png",dpi=130); plt.close(fig)
    return metrics,summary,ctrl
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--seed",nargs="+",type=int,default=[42,73]); p.add_argument("--output",default="results"); a=p.parse_args()
    start=time.perf_counter(); root=Path(a.output); all_m=[]; all_o=[]; all_c=[]
    for seed in a.seed:
        m,o,c=run(seed,root/f"seed_{seed}"); all_m.append(m); all_o.append(o); all_c.append(c)
    for name,parts in [("prediction_all",all_m),("optimisation_all",all_o),("control_all",all_c)]:
        pd.concat(parts).to_csv(root/f"{name}.csv",index=False)
    (root/"run_metadata.json").write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),seconds=time.perf_counter()-start,seeds=a.seed),indent=2))
    print(pd.concat(all_m).round(3).to_string(index=False))
    print(pd.concat(all_o)[["seed","context","candidates","oracle_feasible_rate","base_co2_kg","chosen_co2_kg","base_energy_kwh","chosen_energy_kwh","chosen_oracle_strength"]].round(3).to_string(index=False))
    print(pd.concat(all_c).groupby("policy").mean(numeric_only=True).round(3).to_string())
