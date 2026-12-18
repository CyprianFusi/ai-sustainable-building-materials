# Scientific methods

## Research alignment

Independent AI-assisted portfolio demonstrator for Leibniz University Hannover, Institute of Mechatronic Systems, Learning & Control, research associate vacancy 8916. The group studies joint physical and data-driven modelling, identification, estimation, and control in mechatronic production systems. This project is not commissioned, endorsed, or affiliated with the university.

- Physical domain knowledge + machine learning: nominal engineering surrogate with a learned residual.
- Process analysis: independent hold-out test and material distribution shift, prediction error and uncertainty.
- Multi-objective optimisation: NSGA-II with quality constraint and sustainability accounting.
- Process control: discrete receding-horizon controller with disturbance sensing and online residual bias correction.
- Scientific communication: exact local feature attribution, reproducible artifacts, transparent negative results.

## Synthetic plant and data

The fictional production model uses seven inputs: binder fraction b, clinker fraction c of binder, water/binder ratio w, abstract curing index t, abstract mixing index m, supplementary cementitious material reactivity r, and aggregate moisture h. The latter two are sensed material context, not decisions. All dimensionless ranges and coefficients are deliberately illustrative. No real recipes, kiln parameters or field measurements are used.

Per dry tonne: clinker = 1000 b c, supplementary material = 1000 b (1−c), aggregate = 1000 (1−b); total dry mass is exactly 1000 kg. Added water = 1000 b w. The simplified energy, CO₂ and cost functions in physics.py use weighted component factors and mixing/curing terms; these are fictional accounting factors, not an LCA, emission inventory, price quote, or calibrated plant energy balance. Energy includes illustrative embodied-material energy and process energy, not measured electrical load. Clinker is the proxy for primary resource use, not a complete raw-material lifecycle metric.

Nominal quality surrogate in fictitious MPa:
Q₀ = 40 (b/0.20)^0.45 [c+(1−c)r]^0.8 [0.45/(w+1.1(h−0.03))]^1.25 (0.85+0.30t)(0.93+0.12m).
Synthetic oracle Q* = Q₀ + nonlinear residual in true_strength, with latent coefficients known only to the simulator, not supplied to the regressors. Noisy observed quality adds independent Gaussian error (1.1 MPa ordinary, 1.6 shifted). This construction favors a physics residual model and is not proof of superior real-world generalisation.

Each of two independent seed runs produces 2,400 training, 500 calibration, 600 ordinary test and 600 shifted test rows. Inputs are independently sampled from declared bounds; shift lowers reactivity, raises moisture and noise. Tests never fit the model or calibrator. Seeds 42 and 73 are replicated runs; case IDs are local to each seed. Simulator source and exact data are included.

## Learning and uncertainty

Compare nominal physics; random forest (70 trees); histogram gradient boosting; standardized MLP (48,32 hidden units); and hybrid Q₀ + gradient-boosted residual. Fixed hyperparameters, MLP early-stopping validation drawn internally from training. No model selection on test. Compare RMSE, MAE, mean signed error. For each model, independent calibration residuals yield a split-conformal absolute-error radius, order statistic ceil((n+1)×0.90); prediction interval p ± radius. Nominal marginal coverage assumes exchangeability; conditional and shifted coverage are not guaranteed. Coverage and width reported on both test distributions. Random forest is an ensemble but intervals are conformal residual intervals, not a decomposition of aleatoric/epistemic uncertainty.

Explainability: exact interventional Shapley value summation across all 2^7 coalitions using 12 training rows as an empirical background. Report base value, signed contributions, prediction; local additive identity tested. This is not causal attribution, population-level importance or full SHAP library integration.

## Multi-objective optimisation

Optimise first five inputs within bounds while holding raw material context fixed (nominal, moderate stress, severe shift). NSGA-II via pymoo, population 64, 45 generations, seed equal to experiment seed. Minimise CO₂ proxy, energy proxy, cost and clinker mass. Require the hybrid lower 90% conformal bound ≥ 36 fictitious MPa. This is a model-based feasibility constraint, not an assurance of true quality. Output non-dominated model-feasible candidates; actual oracle quality is evaluated **after** optimisation. Equal-weight mean of min-max-normalised objective values within the returned front selects a demonstrative compromise without looking at oracle strength. Compare fixed nominal operating point with identical material context. Nominal quality is not necessarily equal to chosen candidate quality; savings are relative to a fixed, possibly over-performing baseline, not a same-quality industrial comparison. No true global Pareto optimality guarantee or equal-budget random-search benchmark.

## Closed-loop control

Discrete synthetic state z(k+1)=(1−0.38)z(k)+0.38 Q*(u,d)+noise. The state is an immediately available fictitious quality proxy; real compressive strength is measured after curing and requires a different observer or soft sensor. Target 40, quality floor 36 synthetic MPa. At steps 20 and 48, material reactivity and moisture undergo shifts with stochastic variations. Identical material sequence and disturbance noise for each controller within scenario; 3 scenario seeds per fitted model (6 matched trajectories per controller). Compare fixed input, two-input incremental PI and receding-horizon MPC. PI uses current measured tracking error and bounded integral. MPC uses hybrid prediction plus a filtered online bias estimate from measured transition; enumerates bounded clinker/curing moves, holds each candidate constant over a four-step horizon and assumes current material context stays constant. Stage loss: tracking squared error, soft penalty for predicted floor violation, energy/CO₂ penalties, and move penalties. Hard input/rate limits (clinker and curing). State constraints are soft, not guaranteed. Only first move applied. MPC uses neither oracle predictions nor future disturbances. PI and MPC share actuators, bounds, initial state and measurements; gains and weights illustrative, not independently tuned for fairness/optimality. Report tracking RMSE, quality violation frequency and mean energy, CO₂, cost, clinker. No claims of stability, hardware safety or plant readiness.

## References

- Learning & Control research group: https://www.imes.uni-hannover.de/en/research/research-group-learning-control
- Deb et al. (2002), A fast and elitist multiobjective genetic algorithm: NSGA-II, IEEE Transactions on Evolutionary Computation, doi:10.1109/4235.996017.
- Rawlings, Mayne and Diehl, Model Predictive Control: Theory, Computation, and Design. https://sites.engineering.ucsb.edu/~jbraw/mpc/
- Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. https://arxiv.org/abs/2107.07511
