# Parametric Sweep Walkthrough — Generating the Phase 2 Dataset
### ANSYS Workbench + Fluent (pipe flow)

**Goal:** run your pipe simulation many times, each at a different inlet velocity,
and record the pressure drop — producing the small `velocity → dP` table that
notebook `02_parametric_surrogate.py` learns from.

**End result:** a CSV like

```
inlet_velocity , P_inlet , P_outlet
0.005          , ...     , ...
0.010          , ...     , ...
...
```
(then dP = P_inlet − P_outlet).

> Menu names match recent ANSYS releases (2022R2–2024R2). Older versions are nearly
> identical; a label may sit one menu over.

---

## Prerequisites
- Your project `CFD-ML.wbpj` opens and `dp0` is already solved (it is). A converged
  baseline makes every swept point initialise and converge faster.
- Work on a copy if you want to keep the original untouched
  (Workbench: *File → Save As*).

---

## Step 1 — Make the inlet velocity an INPUT parameter

1. In Workbench, double-click the **Setup** cell of the Fluid Flow (Fluent) system to
   open Fluent.
2. In the tree: **Setup → Boundary Conditions → inlet** (it's a *velocity-inlet*).
   Double-click it.
3. Go to the **Momentum** tab. Find **Velocity Magnitude**.
4. At the right edge of the Velocity Magnitude box there is a small drop-down arrow
   (or a "use input parameter" toggle). Click it and choose **New Input Parameter…**.
5. Name it `inlet_velocity`, keep the current value as the default, click **OK**.
   - The field now shows the parameter name instead of a raw number. ✅ Input done.

*(Tip: anything with that little parameter toggle can be swept — diameter via the mesh,
fluid viscosity, etc. Start with just velocity.)*

---

## Step 2 — Make the pressure drop an OUTPUT parameter

You need a number reported out of every run. Two equivalent ways — pick one.

### Option A — two surface reports (simplest)
1. Tree: **Solution → Report Definitions → New → Surface Report → Area-Weighted Average**.
2. **Field Variable:** Pressure → **Static Pressure**.
   **Surfaces:** select **inlet**. Name it `P_inlet`.
3. Tick **Create Output Parameter**. Click **OK**.
4. Repeat for the **outlet**: new Surface Report, Static Pressure, surface = `outlet`,
   name `P_outlet`, tick **Create Output Parameter**.
   - You'll compute dP = P_inlet − P_outlet later in the table/notebook. ✅

### Option B — one expression that gives dP directly
1. Tree: **Parameters & Customization → Named Expressions → New** (or *Solution →
   Expressions*).
2. Create an expression:
   `dP = AreaAve(StaticPressure, ['inlet']) - AreaAve(StaticPressure, ['outlet'])`
3. Right-click the expression → **Use as Output Parameter** (or tick the output box).
   - Now each run reports `dP` directly. ✅

*(You can also output max velocity, wall shear, mass flow, etc. — add more reports the
same way if you want a richer dataset.)*

---

## Step 3 — Confirm the parameters, then close Fluent
1. Tree: **Parameters & Customization → Parameters** — you should see one **input**
   (`inlet_velocity`) and your **output(s)** (`P_inlet`, `P_outlet` or `dP`).
2. **File → Save Project**, then close Fluent and return to Workbench.
3. A new **Parameter Set** bar now appears in the Workbench Project Schematic. ✅

---

## Step 4 — Define the design points (the velocities to run)

Double-click the **Parameter Set** bar → the **Table of Design Points** opens.
`DP 0` is your current baseline. Add the velocities you want to sweep.

### Choosing the range (keep it laminar)
Transition to turbulence is near **Re ≈ 2300**. For your case
(ρ≈998, μ≈0.001, fluid diameter D≈0.036 m):

```
Re = ρ·V·D / μ   →   V_max(laminar) ≈ 2300·0.001 / (998·0.036) ≈ 0.064 m/s
```

So sweep roughly **V = 0.005 → 0.05 m/s** to stay safely laminar (your baseline is ~0.01).
Use **15–25 points** for a smooth 1-D curve.

### Two ways to fill the table
- **Manual (recommended first):** type values into new rows, e.g.
  0.005, 0.008, 0.011, … up to 0.05. Each new row = one extra simulation.
- **Automated DOE:** drag a **Response Surface Optimization** system from the
  Toolbox onto the project, connect it, and let its **Design of Experiments** generate a
  space-filling set of points automatically (better when you add a 2nd input later).

---

## Step 5 — Run the sweep

1. In the Table of Design Points, make sure the output columns are set to update
   (the cells show as "needs update").
2. Click **Update All Design Points** (top of the table).
   - Workbench feeds each velocity into Fluent, solves, and fills in the outputs —
     one solve per row. For a small laminar pipe this is fast (seconds to a couple of
     minutes each).
3. **Optional — keep each solution file:** right-click a design point → **Retain** (or set
   *Retain* = Yes) only if you need the full fields saved; it uses disk. For the table you
   do **not** need to retain.

---

## Step 6 — Export the results table

1. In the Table of Design Points, right-click the table header → **Export Table Data
   to CSV** (wording varies: "Export Table…"). Save as `doe_results.csv`.
2. Open it and confirm you have one row per design point with columns for
   `inlet_velocity` and your pressure output(s).
3. Put `doe_results.csv` next to `02_parametric_surrogate.ipynb`.

---

## Step 7 — Feed it to the ML notebook

In `02_parametric_surrogate.ipynb`, replace the synthetic Section 1 with:

```python
df = pd.read_csv('doe_results.csv')
df['dP'] = df['P_inlet'] - df['P_outlet']   # skip if you used Option B (dP already there)
```
Set `FEATURES = ['inlet_velocity']`, `TARGET = 'dP'`, then **Run all**.

**Free sanity check:** at low velocity the points follow Hagen–Poiseuille,
`dP = 32·μ·L·V / D²`. At higher velocity they curve **above** the straight line — that
is correct physics, not a sweep error: the entrance length `L_e ≈ 0.05·Re·D` exceeds
the 1 m pipe above V ≈ 0.016 m/s, so the flow is still developing and dP gains a ~V²
entrance loss. The full check is `dP = a·V + b·V²` with `a` near the H–P slope —
`02_parametric_surrogate.py` fits this automatically and saves
`plot_dP_entrance_effect.png`. Only worry if the *low-velocity* points miss the H–P line.

---

## Troubleshooting / tips
- **A design point fails to converge:** open that point's Fluent, check residuals; often
  just needs more iterations or a smaller under-relaxation. Re-update only that row.
- **Outputs come back blank:** the report wasn't marked *Create Output Parameter* —
  redo Step 2.
- **Runs are slow:** initialise each point from the baseline solution (default when
  `dp0` is solved) and cap iterations; laminar pipe flow converges quickly.
- **Want a denser curve later:** just add more rows and *Update All* again — existing
  rows are skipped.
- **Add a 2nd input (e.g. diameter):** expose it as a parameter too, then use the DOE
  system (Step 4) so the points cover the 2-D input space sensibly.
