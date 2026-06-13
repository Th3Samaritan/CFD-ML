# CFD-ML — Machine-Learning Surrogates for Pipe Flow (ANSYS Fluent → ML)

Turning an expensive CFD solver into an **instant predictor**. This project takes a
laminar pipe-flow simulation built in ANSYS Fluent and trains machine-learning
**surrogate models** that reproduce the flow — both the full internal field and the
engineering quantity of interest (pressure drop) — in milliseconds instead of a
full solver run.

It follows the standard ML pipeline end-to-end: **define the problem → generate the
data → prepare it → train → evaluate → use the model.**

---

## Why this matters

High-fidelity CFD is accurate but slow: every design iteration is a fresh solver
run. A trained surrogate learns the input → output mapping once, then answers new
queries instantly — making design sweeps, optimisation, and "what-if" exploration
practical. This is the same digital-twin / simulation-surrogate idea used in
production engineering ML, demonstrated here on a clean, fully-validated case.

---

## The physics (baseline case)

`CFD-ML.wbpj` is a steady, **laminar pipe-flow** case solved in Fluent:

- Pipe radius **0.025 m**, length **1.0 m** (axis along *z*)
- Working fluid: water (ρ ≈ 998 kg/m³, μ ≈ 0.001 Pa·s)
- Reynolds number ≈ **360** → laminar, fully developed
- Validated against theory: a **parabolic axial-velocity profile** and a **linear
  pressure drop** — textbook Hagen–Poiseuille flow.

---

## Two surrogates

| | **Phase 1 — Field reconstruction** | **Phase 2 — Parametric surrogate** |
|---|---|---|
| Question | *"Given a point (x, y, z), what is the flow there?"* | *"Given an inlet velocity / Re, what is the pressure drop?"* |
| Samples | 32,238 cells from one converged run | one row per simulation (parametric sweep) |
| Extra CFD? | No — extracted from the solved case | Yes — automated sweep in Workbench / PyFluent |
| Payoff | Field compression + fast interpolation | The real engineering surrogate: CFD → instant predictor |

### Phase 2 data generation
The parametric dataset is produced by **automated sweeps** — `03_run_sweep_pyfluent.py`
drives Fluent through many inlet velocities and logs `inlet_velocity, P_inlet, P_outlet`
(→ `dP`). See [`ml/sweep_walkthrough.md`](ml/sweep_walkthrough.md) and
[`ml/CFD-ML_walkthrough.md`](ml/CFD-ML_walkthrough.md) for the full pipeline.

---

## Results

**The surrogate generalises to inlet velocities it never saw during training** —
the core requirement for a useful CFD replacement.

| | |
|---|---|
| ![Parity on held-out velocities](ml/run_20260612-215430/fig_01_randomforest_parity_on_held_out_velocities.png) | ![Pressure drop vs velocity](ml/run_20260612-215430/fig_03_dp_vs_velocity_grey_lines_mark_held_out_runs.png) |
| **Parity plot** — predictions vs ground truth on held-out runs. | **ΔP vs inlet velocity** — grey lines mark runs withheld from training. |
| ![Predicted profiles at unseen velocities](ml/run_20260612-215430/fig_04_ml_predicted_profiles_at_velocities_never_simulated.png) | ![Uncertainty calibration](ml/run_20260612-215430/fig_05_is_the_forest_honest_about_its_own_uncertainty_held_out_velo.png) |
| **Predicted velocity profiles** at velocities never simulated. | **Uncertainty honesty** — does the model know what it doesn't know? |

An additional **POD + Gaussian-Process** surrogate compresses the velocity field
onto its dominant modes and predicts them with calibrated uncertainty:

| | |
|---|---|
| ![POD modes](ml/plot_pod_gp_modes.png) | ![POD-GP calibration](ml/plot_pod_gp_calibration.png) |
| **POD modes** of the velocity field. | **Calibration** of the POD-GP surrogate. |

> Honest scope: tree-based models interpolate well across the trained range but
> **cannot extrapolate** beyond it (see
> `fig_06_out_of_distribution_behaviour_trees_cannot_extrapolate.png`) — a deliberate
> demonstration of where data-driven surrogates break and why uncertainty estimates
> matter.

---

## Repository layout

```
CFD-ML.wbpj                 ANSYS Workbench project (baseline case)
pipe.SLDPRT / pipe.STEP     Pipe geometry (SolidWorks / STEP)
ml/
  01_field_surrogate.py         Phase 1 — field reconstruction (RandomForest)
  02_parametric_surrogate.py    Phase 2 — velocity → ΔP surrogate
  03_run_sweep_pyfluent.py      Automated Fluent sweep (PyFluent)
  04..07_*.py                   Sweep logging, full-field dataset builder
  08_pod_gp_surrogate.py        POD + Gaussian-Process field surrogate
  *.ipynb                       Notebook versions of the above
  cfd_field_dataset.csv         Phase 1 dataset (32,238 cells)
  doe_results.csv               Phase 2 sweep results (velocity → ΔP)
  run_20260612-215430/          Representative result figures
  CFD-ML_walkthrough.md         Full step-by-step guide
  sweep_walkthrough.md          How the parametric dataset is generated
```

> Large/regenerable artifacts (the Python venv, ANSYS solver working directories,
> full-field sweep data, and Fluent binaries) are intentionally excluded via
> `.gitignore`. The scripts regenerate them.

---

## Run it

```bash
cd ml
pip install numpy pandas scikit-learn matplotlib
python 01_field_surrogate.py     # Phase 1 — needs only cfd_field_dataset.csv
python 02_parametric_surrogate.py # Phase 2 — needs doe_results.csv
```

Phase 2 dataset generation additionally requires ANSYS Fluent + PyFluent (see the
sweep walkthrough). Everything else runs on CPU with the standard scientific-Python
stack — including Google Colab.

---

## Stack

Python · scikit-learn · NumPy · Pandas · Matplotlib · ANSYS Fluent · PyFluent ·
POD (proper orthogonal decomposition) · Gaussian-Process regression

---

*Built by [Abdulsamad Muyideen](https://th3samaritan.github.io/My-Portfolio) — software & AI engineer applying machine learning to engineering simulation and materials science.*
