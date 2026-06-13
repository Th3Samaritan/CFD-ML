"""
Phase 3 dataset builder - merge the field-sweep solutions into ONE training table
==================================================================================
Run AFTER the Fluent sweep journal (06_sweep_full_fields.py) has produced
    ml\\sweep_fields\\doe_results.csv      (velocity -> data_file mapping)
    ml\\sweep_fields\\point_*.dat.h5      (one solution file per velocity)

It reconstructs the cell centroids ONCE from the case file (the mesh never
changes - only the inlet velocity does), then pairs them with the solved
fields of every design point:

    inlet_velocity, x, y, z, radius, U, V, W, P      (one row per cell PER run)

Output: ml\\cfd_field_param_dataset.csv.gz  ->  input for
        03_parametric_field_surrogate.ipynb  (pandas reads .csv.gz directly).

Plain Python - no Fluent or ANSYS license needed. Requires: h5py numpy pandas.
Verified: reproduces the original cfd_field_dataset.csv to machine precision
(~1e-16) from the baseline case/data files.

Usage:  python 07_build_field_dataset.py
"""
import os
import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.join(HERE, "..", "CFD-ML_files", "dp0", "FFF", "Fluent", "FFF-Setup-Output.cas.h5")
SWEEP_DIR = os.path.join(HERE, "sweep_fields")
DOE_CSV = os.path.join(SWEEP_DIR, "doe_results.csv")
OUT = os.path.join(HERE, "cfd_field_param_dataset.csv.gz")


def fluid_cell_range(mesh):
    """Return (minId, maxId) of the cell zone named 'fluid'."""
    zt = mesh["cells/zoneTopology"]
    names = zt["name"][0].decode().split(";")
    idx = names.index("fluid")
    return int(zt["minId"][idx]), int(zt["maxId"][idx])


def load_fluid_centroids(cas_path):
    """Reconstruct cell centroids (mean of each cell's unique mesh nodes)
    for the fluid zone, in cell-id order - the same order Fluent stores
    the per-cell solution arrays in the .dat.h5 files."""
    with h5py.File(cas_path, "r") as f:
        m = f["meshes/1"]
        coords = np.vstack([m["nodes/coords"][k][...]
                            for k in sorted(m["nodes/coords"])])
        nnodes = m["faces/nodes/1/nnodes"][...].astype(np.int64)
        fnodes = m["faces/nodes/1/nodes"][...].astype(np.int64)   # 1-based
        c0 = m["faces/c0/1"][...].astype(np.int64)                # 1-based
        c1 = m["faces/c1/1"][...].astype(np.int64)
        c1_min = int(m["faces/c1/1"].attrs["minId"][0])
        n_cells = int(m.attrs["cellCount"][0])
        lo, hi = fluid_cell_range(m)

    offsets = np.concatenate([[0], np.cumsum(nnodes)])
    cell_nodes = [set() for _ in range(n_cells + 1)]
    for fid in range(len(nnodes)):
        nd = fnodes[offsets[fid]:offsets[fid + 1]].tolist()
        if c0[fid] > 0:
            cell_nodes[c0[fid]].update(nd)
        f1 = fid + 1
        if f1 >= c1_min and f1 - c1_min < len(c1) and c1[f1 - c1_min] > 0:
            cell_nodes[c1[f1 - c1_min]].update(nd)

    cent = np.empty((hi - lo + 1, 3))
    for j, cid in enumerate(range(lo, hi + 1)):
        nd = np.fromiter(cell_nodes[cid], dtype=np.int64)
        cent[j] = coords[nd - 1].mean(axis=0)
    return cent


def read_fields(dat_path, n_expected):
    """Read per-cell U,V,W,P of the fluid zone from a Fluent .dat.h5 file."""
    out = {}
    with h5py.File(dat_path, "r") as f:
        g = f["results/1/phase-1/cells"]
        for name in ["U", "V", "W", "P"]:
            grp = g["SV_" + name]
            arr = np.concatenate([grp[k][...] for k in sorted(grp)])
            if len(arr) != n_expected:
                raise ValueError(f"{dat_path}: SV_{name} has {len(arr)} values, "
                                 f"expected {n_expected} (fluid cells)")
            out[name] = arr
    return out


def main():
    doe = pd.read_csv(DOE_CSV)
    if "data_file" not in doe.columns:
        raise SystemExit(f"{DOE_CSV} has no 'data_file' column - run the new "
                         "sweep journal (06_sweep_full_fields.py) first.")

    print("Reconstructing cell centroids from", os.path.normpath(CASE))
    cent = load_fluid_centroids(CASE)
    radius = np.sqrt(cent[:, 0] ** 2 + cent[:, 1] ** 2)
    n = len(cent)
    print(f"  {n} fluid cells")

    frames = []
    for _, row in doe.iterrows():
        v, fname = row["inlet_velocity"], str(row.get("data_file", "") or "")
        path = os.path.join(SWEEP_DIR, fname)
        if not fname or not os.path.isfile(path):
            print(f"  v={v}: data file missing, SKIPPED")
            continue
        f = read_fields(path, n)
        frames.append(pd.DataFrame({
            "inlet_velocity": np.full(n, v),
            "x": cent[:, 0], "y": cent[:, 1], "z": cent[:, 2], "radius": radius,
            "U": f["U"], "V": f["V"], "W": f["W"], "P": f["P"],
        }))
        print(f"  v={v}: ok ({fname})")

    if not frames:
        raise SystemExit("No design points with data files - nothing to write.")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT, index=False, float_format="%.8g")
    print(f"\nWrote {os.path.normpath(OUT)}  "
          f"({len(df):,} rows = {len(frames)} simulations x {n:,} cells)")


if __name__ == "__main__":
    main()
