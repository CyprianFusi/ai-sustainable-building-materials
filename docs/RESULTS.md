# Executed experiments — version 1.0

CPU-only Python 3.12, Linux, seeds 42 and 73. The complete run took about 8 seconds in the test environment (not a laptop speed guarantee). There are 8,200 synthetic rows in total: 4,800 training, 1,000 calibration, 1,200 ordinary test, 1,200 shifted test. No external or industrial data.

## Prediction and uncertainty

Mean of the two seed-specific metrics; RMSE in fictional MPa, empirical 90% prediction interval coverage:

| Model | Ordinary RMSE | Shift RMSE | Ordinary coverage | Shift coverage |
|---|---:|---:|---:|---:|
| Physics | 1.909 | 2.551 | 90.3% | 78.7% |
| Random forest | 1.925 | 4.658 | 89.5% | 43.8% |
| Gradient boosting | 1.479 | 3.602 | 90.1% | 45.2% |
| Neural network | 1.241 | 2.466 | 91.1% | 62.9% |
| Hybrid physics + residual | 1.185 | 1.693 | 89.6% | 75.3% |

Hybrid model reduced ordinary RMSE by ~38% and shifted RMSE by ~34% relative to nominal physics. The nominal physical model had higher shifted interval coverage than the hybrid model, and the hybrid's interval undercoverage is substantive. The synthetic oracle is built as a perturbation of the physical baseline by design. Good performance is not proof of real-world generalisation.

## Optimisation

NSGA-II finds model-feasible Pareto candidates with calibrated lower strength bound ≥36 at each material context. At nominal context:
- Seed 42: 17 points, all oracle-feasible. Selected candidate CO₂ proxy 74.03 vs baseline 128.76 kg/dry tonne; energy 97.00 vs 167.63 kWh/dry tonne; oracle strength 37.64.
- Seed 73: 7 points, all oracle-feasible. Selected candidate CO₂ proxy 74.11 and energy 97.36, oracle strength 37.62.
- Relative nominal proxy reduction ~42% for both CO₂ and energy. These are comparisons against a fixed nominal operating point, not equal-quality or field comparisons.

Failure under shift: seed 42 only 8/9 candidate points met oracle quality floor, and selected compromise was slightly below it (35.966). Seed 73 only 10/14 passed; its selected compromise met the threshold (36.601). Do not use these as design recommendations. Confirmatory tests on real data, conservative uncertainty and explicit out-of-distribution abstention would be needed.

## Closed-loop control

Averages of six matched disturbance trajectories per controller (72 time steps each).

| Controller | Tracking RMSE | Quality floor violations | Energy proxy | CO₂ proxy |
|---|---:|---:|---:|---:|
| Fixed | 1.356 | 0% | 168.201 | 128.883 |
| PI | 0.890 | 0% | 162.206 | 124.127 |
| Adaptive receding-horizon MPC | 0.372 | 0% | 147.014 | 101.268 |

MPC tracking RMSE reduced approximately 72.6% versus fixed and 58.2% versus PI; mean energy and CO₂ proxy reductions versus fixed approximately 12.6% and 21.4%. All policies met the floor in these six particular scenarios, so no evidence of superior violation reduction. Controllers use a common simulated immediately observed quality state. No hardware, delayed strength, strong disturbance guarantees or real industrial emissions measured.

## Reproducibility

Per-seed CSVs contain predictions, intervals, model metrics, Pareto candidate metrics, optimisation summaries, closed-loop trajectories, control metrics and input/target data. The local explanation JSON has additive Shapley contributions. PNG files depict the three experiments; run metadata includes Python/platform/duration. Tests cover mass balance, distributions, model intervals, Shapley additivity, constraints, matched disturbances, deterministic simulation and the Streamlit pages.

Automated verification: 11 tests passed, including interactive dashboard actions; one dependency deprecation warning.
