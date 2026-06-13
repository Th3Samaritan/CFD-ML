# =============================================================================
#  Phase 2 sweep - runs INSIDE Fluent's built-in Python (Fluent 2024 R1)
# =============================================================================
#  Run it:  File -> Read -> Journal...  -> select this .py file
#  (or paste into the Console switched to Python).
#
#  In Fluent's Python, the global `solver` IS the settings root, so paths are
#  solver.solution.* / solver.setup.*  (NO .settings, NO .tui).
# =============================================================================
import csv

# ---- CONFIG -----------------------------------------------------------------
INLET   = "inlet"
OUTLET  = "outlet"
N_ITER  = 400
N       = 20          # set to 2 first as a quick test, then back to 20
VELOCITIES = [round(0.005 + (0.05 - 0.005) * i / (N - 1), 5) for i in range(N)]
OUT_CSV = r"C:\Users\MAST\Documents\CFD-ML\ml\doe_results.csv"
# -----------------------------------------------------------------------------

S = solver   # built-in session (settings root)

# --- create the two pressure reports once --------------------------------
rd = S.solution.report_definitions
for name, zone in [("p_in", INLET), ("p_out", OUTLET)]:
    rd.surface[name] = {}
    rd.surface[name].report_type = "surface-areaavg"
    rd.surface[name].field = "pressure"
    rd.surface[name].surface_names = [zone]

def read_pressures():
    res = rd.compute(report_defs=["p_in", "p_out"])
    flat = {}
    for d in (res if isinstance(res, list) else [res]):
        for k, v in d.items():
            flat[k] = float(v[0]) if isinstance(v, (list, tuple)) else float(v)
    return flat["p_in"], flat["p_out"]

def set_velocity(v):
    """Set inlet velocity magnitude. Tries the known API layouts for 2024 R1
    so it works regardless of the exact attribute name; prints which worked
    the first time."""
    vi = S.setup.boundary_conditions.velocity_inlet[INLET]
    attempts = [
        ("momentum.velocity_magnitude.value", lambda: setattr(vi.momentum.velocity_magnitude, "value", float(v))),
        ("momentum.velocity.value",           lambda: setattr(vi.momentum.velocity, "value", float(v))),
        ("momentum.velocity_magnitude",       lambda: setattr(vi.momentum, "velocity_magnitude", float(v))),
        ("set_state velocity_magnitude",      lambda: vi.set_state({"momentum": {"velocity_magnitude": float(v)}})),
        ("set_state velocity",                lambda: vi.set_state({"momentum": {"velocity": float(v)}})),
    ]
    last = None
    for label, fn in attempts:
        try:
            fn()
            if not hasattr(set_velocity, "_ok"):
                set_velocity._ok = label
                print("   (velocity set via:", label + ")")
            return
        except Exception as e:
            last = e
    raise last

# --- sweep ---------------------------------------------------------------
rows = []
for i, v in enumerate(VELOCITIES, 1):
    print("[%d/%d] inlet velocity = %s m/s" % (i, N, v))
    set_velocity(v)
    S.solution.initialization.hybrid_initialize()
    S.solution.run_calculation.iterate(iter_count=N_ITER)
    p_in, p_out = read_pressures()
    dP = p_in - p_out
    print("    P_in=%.4f  P_out=%.4f  dP=%.4f Pa" % (p_in, p_out, dP))
    rows.append((v, p_in, p_out, dP))

with open(OUT_CSV, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["inlet_velocity", "P_inlet", "P_outlet", "dP"])
    w.writerows(rows)
print("WROTE", OUT_CSV)
