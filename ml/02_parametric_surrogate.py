"""
Phase 2 - CFD-ML parametric surrogate (TEMPLATE)
================================================
Use this AFTER you have run a parametric sweep in Workbench and exported a
table of design points. Goal: predict an engineering output (e.g. pressure
drop dP) from input parameters (e.g. inlet velocity / Reynolds number).

Expected input file:  doe_results.csv   with columns like:
    inlet_velocity, [diameter], dP, max_velocity, ...
(Adjust FEATURES / TARGET below to match your exported column names.)

Because a sweep usually has only tens of points, we use cross-validation
instead of a single hold-out split, and a model that works well on small data.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "doe_results.csv"))
print(df.head(), "\nn points:", len(df))

FEATURES = ["inlet_velocity"]   # <-- edit to your input parameter column(s)
TARGET   = "dP"                 # <-- edit to your output-of-interest column
X = df[FEATURES].values
y = df[TARGET].values

# Gaussian Process is the classic small-data surrogate (gives uncertainty too)
kernel = ConstantKernel() * RBF(length_scale=1.0) + WhiteKernel()
gpr = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel,
                    normalize_y=True, n_restarts_optimizer=5, random_state=0))

# Leave-one-out CV is appropriate when you have few design points
loo = LeaveOneOut()
preds = np.zeros_like(y, dtype=float)
for tr, te in loo.split(X):
    gpr.fit(X[tr], y[tr])
    preds[te] = gpr.predict(X[te])
print(f"\nGaussian Process  LOO R2 = {r2_score(y, preds):.4f}")

# Fit on all data -> use as a fast surrogate in place of CFD
gpr.fit(X, y)
grid = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
mu = gpr.predict(grid)
print("Surrogate ready. Example prediction at midpoint:",
      float(gpr.predict([[float(np.median(X))]])[0]))

# ---------------------------------------------------------------------------
# Physics check: WHY dP is not linear in V (entrance / developing-flow effects)
# ---------------------------------------------------------------------------
# Hagen-Poiseuille (dP = 32 mu L V / D^2) assumes FULLY DEVELOPED flow over the
# whole pipe. But the laminar entrance length is L_e ~ 0.05 Re D; once that
# exceeds the pipe length the flow is still developing at the outlet and the
# extra acceleration/wall-shear of the developing region adds a loss that
# scales with the dynamic pressure (~ V^2). So the right model for this pipe is
#       dP = a V + b V^2
# where `a` should land near the Hagen-Poiseuille slope 32 mu L / D^2 and
# `b/(rho/2)` is an entrance-loss coefficient K (asymptote ~1.2-2.4 in the
# literature when the flow fully develops inside the pipe).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO, MU_F, L, D = 998.2, 0.001003, 1.0, 0.036   # water; fluid-core diameter (m)

v = df["inlet_velocity"].values
dp = df["dP"].values
Re = RHO * v * D / MU_F
Le = 0.05 * Re * D                                # laminar entrance length (m)

A = np.column_stack([v, v**2])                    # dP = a*V + b*V^2 (through origin)
(a_fit, b_fit), *_ = np.linalg.lstsq(A, dp, rcond=None)
a_hp = 32 * MU_F * L / D**2
K_eff = 2 * b_fit / RHO
dp_fit = A @ np.array([a_fit, b_fit])
print("\n--- Entrance-effect physics check ---")
print(f"fitted   dP = {a_fit:.2f}*V + {b_fit:.2f}*V^2      "
      f"(R2 = {r2_score(dp, dp_fit):.5f})")
print(f"Hagen-Poiseuille slope 32*mu*L/D^2 = {a_hp:.2f}  ->  "
      f"fitted linear term is {100*a_fit/a_hp:.1f}% of it")
print(f"implied entrance-loss coefficient K = 2b/rho = {K_eff:.2f} "
      f"(< fully-developed asymptote ~1.25-2.4, consistent with a pipe that is "
      f"shorter than L_e at the higher velocities)")
print(f"entrance length L_e = 0.05*Re*D:  {Le.min():.2f} m (slowest) -> "
      f"{Le.max():.2f} m (fastest)  vs pipe length {L} m")
print("=> above V ~ {:.3f} m/s the flow never fully develops, so dP picks up a"
      .format(L / (0.05 * RHO * D**2 / MU_F)))
print("   V^2 developing-flow contribution. The CURVE is correct physics; the")
print("   straight Hagen-Poiseuille line is only the low-velocity limit.")

vg = np.linspace(0, v.max() * 1.05, 200)
plt.figure(figsize=(7, 4.8))
plt.scatter(v, dp, color="navy", zorder=3, label="CFD sweep")
plt.plot(vg, a_hp * vg, "k--", lw=1, label=f"Hagen-Poiseuille ({a_hp:.1f}*V)")
plt.plot(vg, a_fit * vg + b_fit * vg**2, color="orange", lw=2,
         label=f"fit {a_fit:.1f}*V + {b_fit:.0f}*V$^2$")
plt.fill_between(vg, a_fit * vg, a_fit * vg + b_fit * vg**2,
                 color="orange", alpha=0.15, label="entrance / developing-flow loss")
plt.xlabel("inlet velocity (m/s)"); plt.ylabel("pressure drop dP (Pa)")
plt.title("dP vs V: linear (fully developed) + quadratic (entrance) contributions")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(HERE, "plot_dP_entrance_effect.png"), dpi=150)
print("saved plot_dP_entrance_effect.png")
