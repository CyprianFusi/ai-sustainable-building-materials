<div align="center">
  <img src="https://raw.githubusercontent.com/CyprianFusi/genai-business-advisor/main/assets/binati_logo.png" alt="BINATI AI Logo" width="75"/><strong></strong>

  # AI-Powered Sustainable Building Materials Process Optimisation and Control

  _By **Cyprian Fusi @ BINATI AInalytics**_
</div>

**Version 1.0 — CPU-first synthetic research demonstrator for Leibniz University Hannover, Institute of Mechatronic Systems (Learning & Control), vacancy 8916.**

A reproducible digital twin to investigate physics-based modelling, machine learning, uncertainty-aware multi-objective optimisation and adaptive process control in fictional cementitious-material production. Independent AI-assisted portfolio prototype; not affiliated with the university. No real plant or building material specifications.
hetic administrative Quality, Health, Safety and Environment (QHSE) workflows. No actual workplace actions, recommendations about physical safety, or real personnel data.

# Screenshots
<details>
<summary>Click to view application screenshots</summary>

<p align="center">
  <img src="assets/ui_1.png" alt="Process model inputs and headline estimates" width="100%"/>
  <br/><sub><b>Process model workspace.</b> Sliders set the seven synthetic mix and process inputs (binder fraction, clinker fraction, water/binder, curing index, mixing index, SCM reactivity, aggregate moisture). Quality (MPa), energy, CO₂ and cost estimates update live. A banner states this is a fictional simulator.</sub>
</p>

<p align="center">
  <img src="assets/ui_2.png" alt="Model comparison and mass balance" width="100%"/>
  <br/><sub><b>Model comparison with uncertainty.</b> Strength predictions from the physics, random forest, boosting, neural network and hybrid models are shown side by side, with a 90% split-conformal interval and the per-dry-tonne material and impact balance.</sub>
</p>

<p align="center">
  <img src="assets/ui_3.png" alt="Shapley feature attribution for the hybrid model" width="100%"/>
  <br/><sub><b>Explainability.</b> Exact interventional Shapley values for the hybrid prediction against a 12-row empirical background. Water/binder ratio and clinker fraction dominate here. These are model attributions, not causal effects.</sub>
</p>

<p align="center">
  <img src="assets/ui_4.png" alt="Pareto exploration of energy versus CO2" width="100%"/>
  <br/><sub><b>Multi-objective optimisation.</b> Pareto exploration of energy versus CO₂ for a chosen raw-material context, showing the model-feasible candidates and their synthetic-oracle feasibility.</sub>
</p>

<p align="center">
  <img src="assets/ui_5.png" alt="Equal-weight compromise design and candidate table" width="100%"/>
  <br/><sub><b>Compromise solution.</b> The equal-normalised-weight compromise design and the full candidate table. It is illustrative, not a plant recommendation.</sub>
</p>

<p align="center">
  <img src="assets/ui_6.png" alt="Closed-loop disturbance rejection" width="100%"/>
  <br/><sub><b>Closed-loop control.</b> Disturbance-rejection simulation comparing fixed-recipe, PI and MPC policies over a configurable number of batch steps and disturbance seed. The chart shows the quality proxy tracking its target.</sub>
</p>

<p align="center">
  <img src="assets/ui_7.png" alt="Controller actions over the batch" width="100%"/>
  <br/><sub><b>Controller actions.</b> Control trajectories for the fixed, PI and MPC policies over the batch. The fixed policy stays constant. PI and MPC adjust in response to the disturbance.</sub>
</p>

<p align="center">
  <img src="assets/ui_8.png" alt="Controller performance summary" width="100%"/>
  <br/><sub><b>Controller benchmark.</b> Tracking RMSE, quality violations, mean energy and mean CO₂ per policy. MPC tracks best and uses the least energy and CO₂ in this run. The simulated state is a quality proxy, not a measurement of cured strength.</sub>
</p>

</details>

## Quick start (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL Streamlit prints. Precomputed experiment outputs and fitted models allow immediate dashboard use. CPU only; no CUDA, paid API or external dataset. Python dependency installation needs internet. For exact tested direct package versions, use requirements-tested.txt (not a transitive lock). Only load trusted model files; regenerate if package versions differ.

## Reproduce and test

```powershell
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
.\.venv\Scripts\python.exe run_experiments.py --seed 42 73 --output results
.\.venv\Scripts\python.exe -m pytest -q
```

Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python`. A different output folder preserves the included results. The dashboard reads the included results directory and expects seeds 42 and 73. Exact numbers may vary with package versions.

## Workflow

1. **Process model:** vary synthetic inputs, inspect accounting and uncertainty, compare predictions, compute exact interventional Shapley explanation.
2. **Multi-objective optimisation:** explore precomputed fronts, or run NSGA-II for new material context. Compare predicted lower bound with simulator-only oracle quality. Do not treat any candidate as a real recipe.
3. **Closed-loop control:** compare fixed input, incremental PI and constrained receding-horizon MPC under matching disturbances. Run a custom disturbance seed and episode length.
4. **Scientific benchmark:** model comparisons, uncertainty coverage, optimisation results, control plots.
5. **Methods & limitations:** research assumptions, constraints, and transparent limitations.

## Repository contents

- building_ai/physics.py — synthetic simulator and accounting
- building_ai/models.py — nominal, RF, boosting, MLP, hybrid and conformal intervals
- building_ai/optim.py — constrained four-objective NSGA-II
- building_ai/control.py — matched closed-loop benchmark
- building_ai/explain.py — exact interventional Shapley explanation
- run_experiments.py — complete model fitting, evaluation and output pipeline
- app.py — interactive dashboard
- tests/ — automated checks, including dashboard smoke tests
- results/ — both seed datasets, learned models, per-case predictions, metrics, Pareto solutions, control trajectories, explanatory values and figures
- docs/ — scientific methods, results, limitations
- .github/workflows/ci.yml — proposed Linux and Windows test automation

See docs/RESULTS.md for executed findings. Results are not measured industrial performance. No GPU required, no hardware controls, no real workplace data.
