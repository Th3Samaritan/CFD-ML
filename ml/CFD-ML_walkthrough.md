# CFD-ML Walkthrough — Pipe Flow (ANSYS Fluent → Machine Learning)

A start-to-finish guide for turning your Fluent simulation into a machine-learning
project. It follows the standard ML pipeline: **define the problem → get the data →
prepare it → train → evaluate → use the model.** You'll train on the cloud, so every
script here only needs `numpy`, `pandas`, `scikit-learn`, and `matplotlib`.

---

## 0. What you already have

Your project `CFD-ML.wbpj` contains one converged design point (`dp0`) of a
**steady, laminar pipe-flow** case in Fluent:

- Geometry: pipe of radius **0.025 m**, length **1.0 m** (axis along *z*); a fluid
  core (~0.018 m radius, **32,238 cells**) inside a solid-wall region.
- Working fluid: water (ρ ≈ 998 kg/m³, μ ≈ 0.001 Pa·s).
- Reynolds number ≈ **360** → laminar, fully developed.
- Solved fields per cell: pressure `P`, velocity `U, V, W`, density, viscosity.

Sanity checks confirm the physics: a **parabolic axial-velocity profile**
(fastest at the centreline) and a **linear pressure drop** down the pipe —
i.e. textbook Hagen–Poiseuille flow.

> One simulation = one snapshot. ML needs many samples, so there are two ways forward.

---

## The two projects

| | **Phase 1 — Field reconstruction** | **Phase 2 — Parametric surrogate** |
|---|---|---|
| Question | "Given a point (x,y,z), what is the flow there?" | "Given an inlet velocity / Re, what is the pressure drop?" |
| Samples | 32,238 cells from your **one** run | one row per **simulation** (need many runs) |
| New CFD needed? | **No** — ready now | **Yes** — run a sweep in Workbench |
| Value | Learn the full pipeline today; field compression / fast interpolation | The "real" engineering surrogate: replace CFD with an instant predictor |

Do Phase 1 now to learn the mechanics, then Phase 2 for a genuinely useful model.

---

## PHASE 1 — Field reconstruction (ready to run)

### 1.1 The dataset — `cfd_field_dataset.csv`
I extracted it **directly from your Fluent `.cas.h5` + `.dat.h5` files** (no export
needed): cell centroids were reconstructed from the mesh and paired with the solved
fields. 32,238 rows, columns:

```
x, y, z, U, V, W, P, density, viscosity, radius, vel_mag
```

`radius = sqrt(x²+y²)` is an engineered feature — the physics is naturally radial,
so giving the model radius makes the parabolic profile trivial to learn.

### 1.2 Run it (cloud / Google Colab)
1. Upload `cfd_field_dataset.csv` and `01_field_surrogate.py`.
2. `pip install scikit-learn pandas matplotlib` (pre-installed on Colab).
3. `python 01_field_surrogate.py`

### 1.3 What the script does
load → describe → drop constant columns (density, viscosity are constant here) →
features `[x,y,z,radius]`, targets `[U,V,W,P]` → 80/20 split → standard-scale
(fit on train only) → train a **Linear baseline** and a **RandomForest** →
report R²/RMSE per target → save `plot_parity.png` and `plot_velocity_profile.png`.

### 1.4 What to expect (and a key lesson)
- **P: R² ≈ 0.99** and **W: R² ≈ 0.97+** — highly learnable (linear in z, parabolic in r).
- **U, V: low R²** — and that's *correct physics*, not a bug. In fully-developed pipe
  flow the cross-stream velocities are ≈ 0 (numerical noise), so there is almost no
  signal to learn. **Lesson: judge each target against what is physically learnable.**

### 1.5 Ideas to extend Phase 1
- Swap RandomForest for `GradientBoostingRegressor` or a small Keras MLP and compare.
- Predict only the meaningful targets (`W`, `P`).
- Train on a *coarse* subset of cells and predict the rest → mesh super-resolution.

---

## PHASE 2 — Parametric surrogate (the real goal)

A surrogate maps **design/operating inputs → an output of interest**, so you can get
answers in milliseconds instead of re-running CFD. For your pipe, the natural study is
**inlet velocity (or Reynolds number) → pressure drop ΔP**.

### 2.1 Set up the parametric sweep in Workbench (you said you weren't sure how)

**Step A — Expose an input parameter**
1. Open the project in Workbench, double-click the **Fluent Setup** cell.
2. Go to **Boundary Conditions → inlet → Momentum → Velocity Magnitude**.
3. Click the small **P / checkbox** next to the value to mark it a **parameter**
   (it becomes e.g. `inlet-velocity`). Close Fluent.

**Step B — Expose an output parameter**
1. Still in Fluent, create a **Report Definition** for what you want to predict:
   *Results → Reports → Surface Integrals* → **Area-Weighted Average of Static Pressure**
   on the **inlet**, and another on the **outlet**.
2. Mark each report as an **output parameter** (the P checkbox). ΔP = inlet − outlet.
   (You can also parameter-ise max velocity, wall shear, mass flow, etc.)

**Step C — Build the Design of Experiments**
1. Back in Workbench, you'll now see a **Parameter Set** bar. Double-click it.
2. In the **Table of Design Points**, add rows with different inlet-velocity values.
   - Start simple: e.g. 15–30 points spanning your range (say 0.005 → 0.05 m/s),
     keeping flow laminar (Re < ~2000).
   - Or use the **Response Surface / DOE** component (drag *Response Surface
     Optimization* from the Toolbox) to auto-generate a space-filling design.
3. Tick **"Update"** / **Update All Design Points**. Workbench runs Fluent once per row.
   (Enable *Retain* only if you need each solution saved — it uses disk.)

**Step D — Export the results table**
- In the Parameter Set, **right-click the design-point table → Export table to CSV**,
  or copy it out. Save as `doe_results.csv` with columns like
  `inlet_velocity, P_inlet, P_outlet` (compute `dP = P_inlet - P_outlet`).

> Tip: keep the sweep 1-D (just inlet velocity) for your first surrogate. Add a second
> input (e.g. pipe diameter via a CAD/mesh parameter) only once the 1-D version works.

### 2.2 Train the surrogate — `02_parametric_surrogate.py`
Edit `FEATURES`/`TARGET` to match your exported column names, then run it.
With only tens of points it uses **leave-one-out cross-validation** and a
**Gaussian Process** (the classic small-data surrogate — it also returns uncertainty).
Once fit, it predicts ΔP at any inlet velocity instantly.

### 2.3 Validating Phase 2
- Hold out 2–3 design points the model never saw and compare predicted vs CFD ΔP.
- Physical cross-check: at low velocity ΔP follows Hagen–Poiseuille (ΔP = 32 μ L V / D²),
  but our sweep data curves above it — and that's *correct physics*, not an error. The
  laminar entrance length L_e ≈ 0.05·Re·D exceeds the 1 m pipe above V ≈ 0.016 m/s, so
  the flow never fully develops and ΔP gains a developing-flow term ~V². The right law
  for this pipe is **ΔP = a·V + b·V²** (fitted on the full 20-point sweep:
  a ≈ 24.1 ≈ 97% of the H–P slope, b ≈ 341 → entrance-loss K = 2b/ρ ≈ 0.68).
  `02_parametric_surrogate.py` now fits and plots this decomposition
  (`plot_dP_entrance_effect.png`).

---

## PHASE 3 — Parametric FIELD surrogate (the bridge between 1 and 2)

Phase 1 can only interpolate the one simulation it was trained on; Phase 2 generalises
across velocities but only predicts a single scalar. Phase 3 combines them: it learns

```
(x, y, z, radius, inlet_velocity)  →  (W, P)
```

across **all** sweep simulations, so it predicts the **entire flow field at a velocity
you never simulated**. One data row = one (cell, simulation) pair. Validation holds out
*whole simulations* — random cell splits would leak information between neighbouring
cells of the same run.

### 3.1 Generate the data — `06_sweep_full_fields.py`
Same proven journal pattern as `05_sweep_full.py` (Fluent console in Python mode →
*File → Read → Journal…*), but each design point also **writes a `.dat.h5` solution
file** to `ml\sweep_fields\`. It is resumable: if Fluent dies mid-sweep (like the old
run did at point 16/20), just read the journal again — completed points are skipped.

### 3.2 Build the training table — `07_build_field_dataset.py`
Plain Python (no ANSYS license): reconstructs the 32,238 fluid-cell centroids from the
case file once (the mesh never changes) and pairs them with each design point's solved
fields → `cfd_field_param_dataset.csv.gz` (~645k rows). The extraction is verified to
reproduce the original `cfd_field_dataset.csv` to machine precision.

### 3.3 Train — `03_parametric_field_surrogate.ipynb`
Trains a linear baseline + random forest, scores them on **held-out velocities**, then:
parity plots, the predicted velocity profile of an unseen simulation, the dP–velocity
curve vs Hagen–Poiseuille, and full profiles at velocities nobody ever simulated.

---

## Recommended order
1. Run **Phase 1** on the cloud today — get comfortable with the pipeline and plots.
2. Run the **field sweep** journal (`06_sweep_full_fields.py`) in Fluent.
3. Train the **Phase 2 surrogate** on the resulting `doe_results.csv`.
4. Build the field dataset (`07_build_field_dataset.py`) and train the
   **Phase 3 field surrogate** — the model that actually replaces CFD.
5. Extend: add a second input parameter (viscosity is easiest), POD/PCA reduced-order
   model, or a neural-network surrogate.

## Files in this folder
- `cfd_field_dataset.csv` — extracted per-cell dataset (Phase 1 input)
- `01_field_surrogate.py` / `.ipynb` — Phase 1 pipeline (ready to run)
- `02_parametric_surrogate.py` / `.ipynb` — Phase 2 (scalar surrogate on sweep table)
- `05_sweep_full.py` — Fluent journal: 20-point sweep, dP table only (proven to work)
- `06_sweep_full_fields.py` — Fluent journal: same sweep + saves the field per point
- `07_build_field_dataset.py` — merges saved fields → `cfd_field_param_dataset.csv.gz`
- `03_parametric_field_surrogate.ipynb` — Phase 3: full-field surrogate vs velocity,
  plus region-wise errors (§8), UQ calibration (§9), OOD/validity envelope (§10),
  PIDA nondimensional test (§11) and run-artifact logging to `run_logs\` (§12)
- `08_pod_gp_surrogate.py` — Phase 4: POD + Gaussian Process reduced-order model with
  *calibrated* uncertainty (the RF per-tree spread proved uncalibrated; this fixes it)
- `CFD-ML_walkthrough.md` — this guide
