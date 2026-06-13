"""
Phase 1 - CFD-ML field-reconstruction surrogate
================================================
Learns the mapping  (x, y, z) -> (U, V, W, P)  from a single converged
ANSYS Fluent pipe-flow solution. Full ML pipeline end-to-end:
load -> explore -> split -> scale -> train -> evaluate -> visualise.

Dataset: cfd_field_dataset.csv  (one row per fluid cell; 32,238 rows)
Columns: x,y,z, U,V,W,P, density,viscosity, radius, vel_mag
Run:  python 01_field_surrogate.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "cfd_field_dataset.csv")

# 1. LOAD + EXPLORE
df = pd.read_csv(CSV)
print("Dataset shape:", df.shape)
print(df.describe().T[["mean", "min", "max"]].round(5))
const_cols = [c for c in df.columns if df[c].nunique() == 1]
print("\nConstant (dropped) columns:", const_cols)

# 2. FEATURES / TARGETS  (radius engineered because physics is radial)
FEATURES = ["x", "y", "z", "radius"]
TARGETS = ["U", "V", "W", "P"]
X = df[FEATURES].values
Y = df[TARGETS].values

# 3. TRAIN/TEST SPLIT
X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=0.2, random_state=42)

# 4. SCALE (fit on train only)
xs = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = xs.transform(X_tr), xs.transform(X_te)

# 5. TRAIN: linear baseline + random forest
models = {
    "Linear (baseline)": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
}
results = {}
for name, mdl in models.items():
    mdl.fit(X_tr_s, Y_tr)
    pred = mdl.predict(X_te_s)
    r2 = r2_score(Y_te, pred, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(Y_te, pred, multioutput="raw_values"))
    results[name] = (pred, r2, rmse)
    print(f"\n=== {name} ===")
    for i, t in enumerate(TARGETS):
        print(f"  {t:>2}:  R2={r2[i]:.4f}   RMSE={rmse[i]:.3e}")

# 6. VISUALISE
best = "RandomForest"
pred = results[best][0]
fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
for i, t in enumerate(TARGETS):
    a = ax[i]
    a.scatter(Y_te[:, i], pred[:, i], s=3, alpha=0.3)
    lo, hi = Y_te[:, i].min(), Y_te[:, i].max()
    a.plot([lo, hi], [lo, hi], "r--", lw=1)
    a.set_xlabel(f"CFD {t}"); a.set_ylabel(f"ML {t}")
    a.set_title(f"{t}   R2={results[best][1][i]:.3f}")
fig.suptitle(f"Parity plots - {best} surrogate (held-out cells)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "plot_parity.png"), dpi=120)

mid = (np.abs(df["z"] - 0.5) < 0.03).values
order = np.argsort(df["radius"].values[mid])
r_mid = df["radius"].values[mid][order]
w_cfd = df["W"].values[mid][order]
w_ml = models[best].predict(xs.transform(df[FEATURES].values[mid]))[:, 2][order]
fig2, ax2 = plt.subplots(figsize=(6, 4.5))
ax2.scatter(r_mid, w_cfd, s=6, label="CFD", color="navy")
ax2.scatter(r_mid, w_ml, s=6, label="ML surrogate", color="orange", alpha=0.6)
ax2.set_xlabel("radius (m)"); ax2.set_ylabel("axial velocity W (m/s)")
ax2.set_title("Velocity profile at mid-pipe (z=0.5): CFD vs ML")
ax2.legend(); fig2.tight_layout()
fig2.savefig(os.path.join(HERE, "plot_velocity_profile.png"), dpi=120)
print("\nSaved: plot_parity.png, plot_velocity_profile.png\nDone.")
