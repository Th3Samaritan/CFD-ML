"""
Phase 4 - POD + Gaussian Process reduced-order model (trustworthy UQ)
=====================================================================
Section 9 of the Phase 3 notebook showed the random forest's per-tree spread is
NOT a calibrated uncertainty (spearman ~0.13 for W and negative for P). This
script does UQ the standard research way instead:

  1. POD (SVD) compresses each simulation's field into a few mode coefficients
     - possible because all runs share the same mesh and cell ordering.
  2. A Gaussian Process regresses each coefficient vs inlet velocity,
     returning a mean AND a standard deviation.
  3. Reconstruction gives the full field at any velocity with a per-cell
     uncertainty band, validated on held-out simulations and CHECKED for
     calibration (does +-2 sigma actually contain ~95% of the truth?).

Input : cfd_field_param_dataset.csv.gz  (from 07_build_field_dataset.py)
Output: plot_pod_gp_modes.png, plot_pod_gp_profile.png, plot_pod_gp_calibration.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
ENERGY = 0.9999            # keep POD modes until this fraction of variance
TARGETS = ["W", "P"]

df = pd.read_csv(os.path.join(HERE, "cfd_field_param_dataset.csv.gz"))
vels = np.sort(df["inlet_velocity"].unique())
n_cells = (df["inlet_velocity"] == vels[0]).sum()
assert len(df) == len(vels) * n_cells, "runs have unequal cell counts"
df = df.sort_values("inlet_velocity", kind="stable")   # cells stay in mesh order per run

TEST_VELS = vels[2:-2:4]                               # same held-out runs as the notebook
is_test = np.isin(vels, TEST_VELS)
print(f"{len(vels)} sims x {n_cells} cells; held-out velocities: {TEST_VELS}")

radius = df["radius"].values[:n_cells]                 # identical for every run


def fit_pod_gp(field):
    """field: (n_runs, n_cells). Returns predictions + sigma on TEST_VELS."""
    S = field[~is_test].T                              # (n_cells, n_train) snapshots
    mean = S.mean(axis=1)
    A = S - mean[:, None]
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    energy = np.cumsum(s**2) / np.sum(s**2)
    k = int(np.searchsorted(energy, ENERGY) + 1)
    Uk = U[:, :k]
    coeff = Uk.T @ A                                   # (k, n_train)

    Xtr = vels[~is_test].reshape(-1, 1)
    Xte = vels[is_test].reshape(-1, 1)
    mu = np.zeros((k, is_test.sum()))
    sd = np.zeros_like(mu)
    gps = []
    for i in range(k):
        gp = GaussianProcessRegressor(
            kernel=ConstantKernel() * RBF(length_scale=0.02) + WhiteKernel(1e-8, (1e-12, 1e-2)),
            normalize_y=True, n_restarts_optimizer=8, random_state=0)
        gp.fit(Xtr, coeff[i])
        mu[i], sd[i] = gp.predict(Xte, return_std=True)
        gps.append(gp)

    pred = mean[:, None] + Uk @ mu                     # (n_cells, n_test)
    # total uncertainty = GP coefficient uncertainty + POD truncation error.
    # Without the truncation term sigma is wildly overconfident: the GP interpolates
    # 16 nearly noiseless points, so its own std is ~0 while the real error floor is
    # whatever the discarded modes contained.
    resid = A - Uk @ (Uk.T @ A)                        # training residual per cell
    sigma_trunc = resid.std(axis=1)
    sigma = np.sqrt((Uk**2) @ (sd**2) + sigma_trunc[:, None] ** 2)
    return pred, sigma, k, energy, coeff, gps, Uk, mean


results = {}
for t in TARGETS:
    field = df[t].values.reshape(len(vels), n_cells)
    truth = field[is_test].T                           # (n_cells, n_test)
    pred, sigma, k, energy, coeff, gps, Uk, mean = fit_pod_gp(field)

    r2 = r2_score(truth.ravel(), pred.ravel())
    rmse = float(np.sqrt(mean_squared_error(truth.ravel(), pred.ravel())))
    z = (truth - pred) / np.maximum(sigma, 1e-30)
    in1 = float(np.mean(np.abs(z) <= 1)) * 100
    in2 = float(np.mean(np.abs(z) <= 2)) * 100
    rho = pd.Series(np.abs(truth - pred).ravel()).corr(
        pd.Series(np.broadcast_to(sigma, truth.shape).ravel()), method="spearman")
    results[t] = dict(pred=pred, sigma=sigma, truth=truth, k=k, coeff=coeff,
                      gps=gps, r2=r2, rmse=rmse, in1=in1, in2=in2, rho=rho, z=z)
    print(f"\n{t}: {k} POD modes reach {100*ENERGY}% energy "
          f"(mode 1 alone: {100*energy[0]:.2f}%)")
    print(f"   held-out field  R2 = {r2:.4f}   RMSE = {rmse:.3e}")
    print(f"   calibration: {in1:.1f}% of cells within 1 sigma (ideal 68.3), "
          f"{in2:.1f}% within 2 sigma (ideal 95.4)")
    print(f"   spearman(|err|, sigma) = {rho:.2f}   "
          f"(random forest per-tree spread scored ~0.13 / -0.32)")

# ---- plot 1: GP through the first two mode coefficients --------------------
fig, axes = plt.subplots(len(TARGETS), 2, figsize=(11, 7))
vg = np.linspace(vels.min(), vels.max(), 200).reshape(-1, 1)
for r, t in enumerate(TARGETS):
    for m in range(min(2, results[t]["k"])):
        ax = axes[r, m]
        gm, gs = results[t]["gps"][m].predict(vg, return_std=True)
        ax.plot(vg, gm, color="seagreen", lw=1.5)
        ax.fill_between(vg[:, 0], gm - 2 * gs, gm + 2 * gs, color="seagreen", alpha=0.2,
                        label="GP +-2 sigma")
        ax.scatter(vels[~is_test], results[t]["coeff"][m], color="navy", s=25,
                   label="train sims", zorder=3)
        ax.set_xlabel("inlet velocity (m/s)")
        ax.set_ylabel(f"{t} mode-{m+1} coefficient")
        ax.legend(fontsize=8)
fig.suptitle("GP regression of POD mode coefficients vs velocity")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "plot_pod_gp_modes.png"), dpi=150)

# ---- plot 2: held-out profile with a credible band -------------------------
ti = len(TEST_VELS) // 2
v_show = TEST_VELS[ti]
mid = np.abs(df["z"].values[:n_cells] - 0.5) < 0.03
order = np.argsort(radius[mid])
r_mid = radius[mid][order]
w = results["W"]
plt.figure(figsize=(6.5, 4.5))
plt.scatter(r_mid, w["truth"][mid, ti][order], s=6, color="navy", label=f"CFD (v={v_show})")
plt.plot(r_mid, w["pred"][mid, ti][order], color="orange", lw=1.5, label="POD+GP mean")
plt.fill_between(r_mid,
                 (w["pred"] - 2 * w["sigma"])[mid, ti][order],
                 (w["pred"] + 2 * w["sigma"])[mid, ti][order],
                 color="orange", alpha=0.3, label="+-2 sigma")
plt.xlabel("radius (m)"); plt.ylabel("axial velocity W (m/s)")
plt.title(f"Held-out velocity {v_show} m/s - prediction WITH uncertainty band")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(HERE, "plot_pod_gp_profile.png"), dpi=150)

# ---- plot 3: calibration histogram ------------------------------------------
fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 4))
grid = np.linspace(-4, 4, 200)
for i, t in enumerate(TARGETS):
    z = np.clip(results[t]["z"].ravel(), -4, 4)
    axes[i].hist(z, bins=60, density=True, color="steelblue", alpha=0.8)
    axes[i].plot(grid, np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1,
                 label="ideal N(0,1)")
    axes[i].set_xlabel(f"z = (CFD - pred) / sigma   [{t}]")
    axes[i].set_title(f"{t}: {results[t]['in2']:.1f}% within 2 sigma (ideal 95.4%)")
    axes[i].legend()
fig.suptitle("Is the GP uncertainty calibrated? (held-out simulations)")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "plot_pod_gp_calibration.png"), dpi=150)

print("\nsaved: plot_pod_gp_modes.png, plot_pod_gp_profile.png, plot_pod_gp_calibration.png")
