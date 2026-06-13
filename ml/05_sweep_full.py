# =============================================================================
#  CFD-ML Phase 2 sweep - FULL 20-point run, self-logging  (Fluent 2024 R1)
#  RUN:  console in Python mode -> File -> Read -> Journal... -> 05_sweep_full.py
#  Auto-detects the correct 'iterate' argument so it never stops at a prompt.
#  Writes ml\sweep\run_log.txt and ml\sweep\doe_results.csv (I read both).
# =============================================================================
import csv, traceback

S = solver
LOG = r"C:\Users\MAST\Documents\CFD-ML\ml\sweep\run_log.txt"
OUT = r"C:\Users\MAST\Documents\CFD-ML\ml\sweep\doe_results.csv"

INLET, OUTLET = "inlet", "outlet"
N_ITER = 300
N = 20
VELS = [round(0.005 + (0.05 - 0.005) * i / (N - 1), 5) for i in range(N)]

def log(m):
    with open(LOG, "a") as f:
        f.write(str(m) + "\n")
    print(m)

open(LOG, "w").close()

def set_velocity(v):
    vi = S.setup.boundary_conditions.velocity_inlet[INLET]
    try:
        vi.momentum.velocity.value = float(v); return
    except Exception:
        vi.momentum.velocity_magnitude.value = float(v)

# ---- figure out the correct iterate-count argument ONCE -----------------
_itr = S.solution.run_calculation.iterate
_argnames = []
for a in ("argument_names", "arguments"):
    if hasattr(_itr, a):
        try:
            _argnames = list(getattr(_itr, a))
        except Exception:
            pass
        break
_count_kw = None
for n in _argnames:
    ln = n.lower()
    if "iter" in ln or "count" in ln or "number" in ln:
        _count_kw = n; break

def do_iterate(n):
    # keyword form proved to drop to an interactive prompt, so try POSITIONAL
    # first (most likely correct in this build); fall back to keyword only on
    # a TypeError.
    try:
        _itr(n)
    except TypeError:
        _itr(**{_count_kw or "iter_count": n})

def read_pressures():
    rd = S.solution.report_definitions
    res = rd.compute(report_defs=["p_in", "p_out"])
    flat = {}
    for d in (res if isinstance(res, list) else [res]):
        if isinstance(d, dict):
            for k, val in d.items():
                flat[k] = float(val[0]) if isinstance(val, (list, tuple)) else float(val)
    return flat.get("p_in"), flat.get("p_out")

try:
    log("START full sweep, %d points" % len(VELS))
    log("iterate arg names: %r  -> using: %r" % (_argnames, _count_kw))

    rd = S.solution.report_definitions
    for name, zone in [("p_in", INLET), ("p_out", OUTLET)]:
        try:
            rd.surface[name] = {}
            rd.surface[name].report_type = "surface-areaavg"
            rd.surface[name].field = "pressure"
            rd.surface[name].surface_names = [zone]
        except Exception as e:
            log("  report-create %s WARN: %s" % (name, e))

    rows = []
    for i, v in enumerate(VELS, 1):
        log("[%d/%d] v=%s" % (i, len(VELS), v))
        set_velocity(v)
        S.solution.initialization.hybrid_initialize()
        do_iterate(N_ITER)
        p_in, p_out = read_pressures()
        dP = (p_in - p_out) if (p_in is not None and p_out is not None) else None
        log("  P_in=%s P_out=%s dP=%s" % (p_in, p_out, dP))
        rows.append((v, p_in, p_out, dP))
        # write incrementally so progress is never lost
        with open(OUT, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["inlet_velocity", "P_inlet", "P_outlet", "dP"])
            w.writerows(rows)

    log("WROTE " + OUT)
    log("DONE OK")
except Exception:
    log("EXCEPTION:\n" + traceback.format_exc())
    log("DONE WITH ERROR")
