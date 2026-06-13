"""
Phase 2 data generation via PyFluent (NOT PyMAPDL — that's for structural MAPDL).
================================================================================
Automates the parametric sweep: loads your Fluent case, loops over a list of
inlet velocities, solves each, reads inlet/outlet static pressure, and writes
doe_results.csv  ->  feed straight into 02_parametric_surrogate.ipynb.

RUN THIS ON THE MACHINE WHERE ANSYS FLUENT IS INSTALLED (it needs a license).
The ML notebooks can still run on the cloud afterwards.

Setup (once):
    pip install ansys-fluent-core
    # Fluent must be installed locally; PyFluent auto-detects AWP_ROOT*.
    # If not found, set e.g.:  set AWP_ROOT242=C:\\Program Files\\ANSYS Inc\\v242

Usage:
    python 03_run_sweep_pyfluent.py
"""
import os
import csv
import numpy as np
import ansys.fluent.core as pyfluent

# ----------------------------------------------------------------------
# CONFIG  -- edit these to taste
# ----------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
# Your converged case file (adjust path if you move this script):
CASE = os.path.abspath(os.path.join(
    HERE, "..", "CFD-ML_files", "dp0", "FFF", "Fluent", "FFF-1.cas.h5"))

INLET_ZONE  = "inlet"      # velocity-inlet zone name (confirmed from your mesh)
OUTLET_ZONE = "outlet"     # pressure-outlet zone name
N_ITER      = 400          # iterations per design point (laminar pipe converges fast)
N_CORES     = 4
OUT_CSV     = os.path.join(HERE, "doe_results.csv")

# Velocities to sweep. Stay laminar: for your pipe Re=2300 -> V ~ 0.064 m/s,
# so 0.005..0.05 is safe. 20 points gives a smooth curve.
VELOCITIES = np.linspace(0.005, 0.05, 20)

# ----------------------------------------------------------------------
# LAUNCH FLUENT
# ----------------------------------------------------------------------
print("Launching Fluent...")
solver = pyfluent.launch_fluent(
    mode="solver", dimension=3, precision="double",
    processor_count=N_CORES, ui_mode="no_gui",
)
print("Reading case:", CASE)
solver.settings.file.read_case(file_name=CASE)

# ----------------------------------------------------------------------
# Define two output reports ONCE (area-weighted avg static pressure)
# ----------------------------------------------------------------------
rd = solver.settings.solution.report_definitions
for name, zone in [("p_in", INLET_ZONE), ("p_out", OUTLET_ZONE)]:
    rd.surface[name] = {}
    rd.surface[name].report_type = "surface-areaavg"
    rd.surface[name].field = "pressure"
    rd.surface[name].surface_names = [zone]

def read_pressures():
    """Return (P_inlet, P_outlet). compute() return shape varies by version,
    so we parse defensively."""
    res = rd.compute(report_defs=["p_in", "p_out"])
    flat = {}
    items = res if isinstance(res, list) else [res]
    for d in items:
        for k, v in d.items():
            flat[k] = float(v[0]) if isinstance(v, (list, tuple)) else float(v)
    return flat["p_in"], flat["p_out"]

def set_inlet_velocity(v):
    """Set velocity-inlet magnitude via TUI (stable across versions)."""
    solver.tui.define.boundary_conditions.set.velocity_inlet(
        INLET_ZONE, (), "vmag", "no", float(v), "quit"
    )

# ----------------------------------------------------------------------
# SWEEP LOOP  -- write CSV incrementally so progress is never lost
# ----------------------------------------------------------------------
with open(OUT_CSV, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["inlet_velocity", "P_inlet", "P_outlet", "dP"])
    for i, v in enumerate(VELOCITIES, 1):
        print(f"\n[{i}/{len(VELOCITIES)}] inlet velocity = {v:.4f} m/s")
        set_inlet_velocity(v)
        solver.tui.solve.initialize.hyb_initialization()
        solver.tui.solve.iterate(N_ITER)
        p_in, p_out = read_pressures()
        dP = p_in - p_out
        print(f"   P_in={p_in:.4f}  P_out={p_out:.4f}  dP={dP:.4f} Pa")
        w.writerow([f"{v:.6f}", p_in, p_out, dP])
        fh.flush()

print(f"\nDone. Wrote {OUT_CSV}")
solver.exit()
