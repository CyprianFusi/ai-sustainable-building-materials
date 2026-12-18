import numpy as np
import pytest
from pathlib import Path
from building_ai.physics import *
from building_ai.models import ModelSuite
from building_ai.optim import optimise,choose_compromise
from building_ai.control import simulate
from building_ai.explain import shapley
@pytest.fixture(scope="module")
def suite():
    d=splits(42); return d,ModelSuite(42).fit(d["train"],d["cal"])
def test_mass_balance():
    d=generate(40,12,"a"); assert np.allclose(d.dry_mass_kg,1000)
    assert (d[["energy_kwh","co2_kg","cost_units"]]>0).all().all()
def test_reproducible_splits():
    d=splits(42); assert d["test"].equals(splits(42)["test"])
    assert len(set.union(*[set(v.case_id) for v in d.values()]))==sum(map(len,d.values()))
def test_shift():
    d=splits(42); assert d["shift"].scm_reactivity.mean()<d["test"].scm_reactivity.mean()
def test_predict(suite):
    d,m=suite; x=d["test"][FEATURES].to_numpy()
    for name in m.names:
        assert np.isfinite(m.predict(name,x)).all()
        lo,hi=m.interval(name,x); assert (hi>=lo).all()
def test_calibration_quantile(suite):
    d,m=suite
    for name in m.names:
        lo,hi=m.interval(name,d["cal"][FEATURES])
        assert np.mean((d["cal"].strength_mpa>=lo)&(d["cal"].strength_mpa<=hi))>=.90
def test_shapley_efficiency(suite):
    d,m=suite; r=shapley(m,NOMINAL,d["train"][FEATURES].iloc[:5])
    assert r["base"]+sum(r["contributions"].values())==pytest.approx(r["prediction"])
def test_pareto_constraints(suite):
    _,m=suite; df=optimise(m,seed=42,pop=32,generations=12)
    assert len(df)>0 and (df.lower90>=QUALITY_MIN-1e-7).all()
    assert np.all(df[FEATURES].to_numpy()>=LOW-1e-9)
    assert np.all(df[FEATURES].to_numpy()<=HIGH+1e-9)
    assert choose_compromise(df).lower90>=QUALITY_MIN-1e-7
def test_controller_reproducibility(suite):
    _,m=suite; a=simulate(m,"mpc",42,18); b=simulate(m,"mpc",42,18)
    assert a.equals(b)
    assert np.max(np.abs(np.diff(a.clinker_fraction)))<=.120001
    assert np.max(np.abs(np.diff(a.curing_index)))<=.180001
def test_matched_disturbances(suite):
    _,m=suite; a=simulate(m,"fixed",42,55); b=simulate(m,"pi",42,55)
    assert np.array_equal(a.reactivity,b.reactivity) and np.array_equal(a.moisture,b.moisture)
def test_dashboard():
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py")).run(timeout=30)
    assert not a.exception
    for page in ["Multi-objective optimisation","Closed-loop control","Scientific benchmark","Methods & limitations"]:
        a.sidebar.radio[0].set_value(page).run(timeout=30); assert not a.exception
def test_dashboard_actions():
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py")).run(timeout=30)
    a.button[0].click().run(timeout=30)
    assert not a.exception
    a.sidebar.radio[0].set_value("Multi-objective optimisation").run(timeout=30)
    a.checkbox[0].check().run(timeout=30)
    a.button[0].click().run(timeout=30)
    assert not a.exception
    a.sidebar.radio[0].set_value("Closed-loop control").run(timeout=30)
    a.button[0].click().run(timeout=30)
    assert not a.exception
