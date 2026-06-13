# =============================================================================
#  CFD-ML Phase 2 sweep - in-Fluent Python, self-logging  (Fluent 2024 R1)
#  RUN:  File -> Read -> Journal...  -> select this .py   (do NOT paste it)
#  Writes  ml\sweep\run_log.txt  and  ml\sweep\doe_results.csv  (I can read both).
#  Starts as a 2-POINT TEST. Once it works, change VELS to the full list.
# =============================================================================
import csv, traceback

S = solver
LOG = r"C:\Users\MAST\Documents\CFD-ML\ml\sweep\run_log.txt"
OUT = r"C:\Users\MAST\Documents\CFD-ML\ml\sweep\doe_results.csv"

INLET, OUTLET = "inlet", "outlet"
N_ITER = 300
VELS = [0.005, 0.05]          # TEST: 2 points. Later: full sweep list.

def log(msg):
    with open(LOG, "a") as f:
        f.write(str(msg) + "\n")
    print(msg)

open(LOG, "w").close()

def set_velocity(v):
    vi = S.setup.boundary_conditions.velocity_inlet[INLET]
    attempts = [
        ("momentum.velocity_magnitude.value", lambda: setattr(vi.momentum.velocity_magnitude, "value", float(v))),
        ("momentum.velocity.value",           lambda: setattr(vi.momentum.velocity, "value", float(v))),
        ("set_state vmag",                    lambda: vi.set_state({"momentum": {"velocity_magnitude": float(v)}})),
        ("set_state velocity",                lambda: vi.set_state({"momentum": {"velocity": float(v)}})),
    ]
    last = None
    for label, fn in attempts:
        try:
            fn(); return label
        except Exception as e:
            last = e
    raise last

def read_pressures():
    rd = S.solution.report_definitions
    res = rd.compute(report_defs=["p_in", "p_out"])
    log("  compute raw -> " + repr(res))
    flat = {}
    for d in (res if isinstance(res, list) else [res]):
        if isinstance(d, dict):
            for k, val in d.items():
                flat[k] = float(val[0]) if isinstance(val, (list, tuple)) else float(val)
    return flat.get("p_in"), flat.get("p_out")

try:
    log("START sweep, %d points" % len(VELS))

    # --- create the two pressure reports once ---
    rd = S.solution.report_definitions
    for name, zone in [("p_in", INLET), ("p_out", OUTLET)]:
        try:
            rd.surface[name] = {}
            rd.surface[name].report_type = "surface-areaavg"
            rd.surface[name].field = "pressure"
            rd.surface[name].surface_names = [zone]
        except Exception as e:
            log("  report-create %s WARN: %s" % (name, e))
    log("reports present: " + str(list(rd.surface.keys())))

    rows = []
    for i, v in enumerate(VELS, 1):
        log("[%d/%d] v=%s" % (i, len(VELS), v))
        how = set_velocity(v)
        log("  velocity set via: " + how)
        S.solution.initialization.hybrid_initialize()
        log("  initialized; iterating %d..." % N_ITER)
        S.solution.run_calculation.iterate(iter_count=N_ITER)
        log("  iterate done")
        p_in, p_out = read_pressures()
        dP = (p_in - p_out) if (p_in is not None and p_out is not None) else None
        log("  P_in=%s P_out=%s dP=%s" % (p_in, p_out, dP))
        rows.append((v, p_in, p_out, dP))

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["inlet_velocity", "P_inlet", "P_outlet", "dP"])
        w.writerows(rows)
    log("WROTE " + OUT)
    log("DONE OK")

except Exception:
    log("EXCEPTION:\n" + traceback.format_exc())
    log("DONE WITH ERROR")
