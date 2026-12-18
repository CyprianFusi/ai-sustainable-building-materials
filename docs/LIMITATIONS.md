# Limitations and research integrity

- All cases, factors, quality targets and plant dynamics are synthetic. Do not use these numbers as mix designs, construction specifications, operating guidance, or validated sustainability claims.
- The oracle is a deliberately simple nonlinear perturbation of the nominal model, favoring residual learning; true plants may behave differently.
- Independent input sampling ignores many real input correlations, equipment constraints, time delays, chemistry, curing kinetics and moisture transport. No field data, standards compliance, lifecycle assessment, sensor validation or real plant integration.
- Split-conformal intervals guarantee neither conditional coverage nor coverage under material shift. The optimisation uses a model-based lower bound and oracle checks show possible quality violations.
- Optimisation results depend on bounds, proxy costs, objective weighting, seed and solver budget. The reference fixed design may have a substantial quality margin; comparisons are not equal measured strength.
- The control benchmark assumes immediate access to a simulated quality state; no delayed real strength measurements. Forecasts freeze material context; MPC enumerates constant moves, not arbitrary future sequences. It uses soft quality penalties, hard actuator constraints, and no formal robustness/stability guarantees.
- Controller comparison is illustrative rather than a fully tuned engineering baseline study, with just six paired disturbance scenarios.
- The saved joblib artifacts are Python pickle-based; load only trusted files from this verified repository or regenerate locally. Dependency changes may require retraining.
- Two seeds and one synthetic family do not establish external validity. No novelty, peer review, hardware-in-loop testing, real CO₂ savings or productivity improvement claimed.
- AI-assisted portfolio artifact: independently run, understand and extend methods before presenting; distinguish actual contributions from assisted development.
- Tested on Linux CPU, not on physical Windows/RTX 4050 hardware. Proposed CI workflow has not been executed on GitHub.
