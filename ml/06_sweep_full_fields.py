# =============================================================================
#  CFD-ML Phase 3 sweep - 20 points, saves the FULL FIELD at every point
#  (Fluent 2024 R1, journal style - same pattern as the working 05_sweep_full.py)
#
#  RUN:  console in Python mode -> File -> Read -> Journal... -> this file
#
#  Per design point it:
#    1. sets the inlet velocity            (same as 05)
#    2. hybrid-initialises + iterates      (same as 05)
#    3. reads P_in / P_out reports         (same as 05)
#    4. NEW: writes a data file  ml\sweep_fields\point_NN_v<vel>.dat.h5
#
#  Outputs:
#    ml\sweep_fields\run_log.txt       - progress log (read this if it stops)
#    ml\sweep_fields\doe_results.csv   - velocity, P_in, P_out, dP, data_file
#    ml\sweep_fields\point_*.dat.h5    - one solution file per velocity
#
#  RESUME: if it crashes or Fluent dies (like the old run did at point 16),
#  just Read -> Journal this file again: points whose row AND data file
#  already exist are skipped automatically.
#
#  Afterwards run (plain Python, no Fluent needed):
#      python 07_build_field_dataset.py
# =============================================================================
import csv, os, traceback

S = solver
DIR = r"C:\Users\MAST\Documents\CFD-ML\ml\sweep_fields"
LOG = os.path.join(DIR, "run_log.txt")
OUT = os.path.join(DIR, "doe_results.csv")

INLET, OUTLET = "inlet", "outlet"
N_ITER = 300
N = 20
VELS = [round(0.005 + (0.05 - 0.005) * i / (N - 1), 5) for i in range(N)]

if not os.path.isdir(DIR):
    os.makedirs(DIR)

def log(m):
    with open(LOG, "a") as f:
        f.write(str(m) + "\n")
    print(m)

# ---- resume support: load rows from a previous (partial) run --------------
done = {}                       # velocity -> existing CSV row
if os.path.isfile(OUT):
    with open(OUT) as fh:
        for row in csv.DictReader(fh):
            fn = row.get("data_file", "")
            if fn and os.path.isfile(os.path.join(DIR, fn)):
                done[float(row["inlet_velocity"])] = row

log("START field sweep, %d points (%d already done, will skip)"
    % (len(VELS), len(done)))

def set_velocity(v):
    vi = S.setup.boundary_conditions.velocity_inlet[INLET]
    try:
        vi.momentum.velocity.value = float(v); return
    except Exception:
        vi.momentum.velocity_magnitude.value = float(v)

# ---- figure out the correct iterate-count argument ONCE (as in 05) --------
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

def write_data_file(path):
    """Write the solved fields to <path>.dat.h5. API name varies by build,
    so try each known form and log which one worked."""
    attempts = [
        ("file.write(file_type='data')",
         lambda: S.file.write(file_type="data", file_name=path)),
        ("file.write_data()",
         lambda: S.file.write_data(file_name=path)),
        ("tui write-data",
         lambda: S.tui.file.write_data(path)),
    ]
    for label, fn in attempts:
        try:
            fn()
            log("  data file written via %s" % label)
            return True
        except Exception as e:
            log("  write attempt [%s] failed: %s" % (label, e))
    return False

try:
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
        if v in done:
            log("[%d/%d] v=%s  (already done, skipping)" % (i, len(VELS), v))
            rows.append([done[v]["inlet_velocity"], done[v]["P_inlet"],
                         done[v]["P_outlet"], done[v]["dP"], done[v]["data_file"]])
            continue

        log("[%d/%d] v=%s" % (i, len(VELS), v))
        set_velocity(v)
        S.solution.initialization.hybrid_initialize()
        do_iterate(N_ITER)
        p_in, p_out = read_pressures()
        dP = (p_in - p_out) if (p_in is not None and p_out is not None) else None
        log("  P_in=%s P_out=%s dP=%s" % (p_in, p_out, dP))

        fname = "point_%02d_v%s.dat.h5" % (i, v)
        ok = write_data_file(os.path.join(DIR, fname))
        if not ok:
            fname = ""
            log("  WARN: no data file for this point - field dataset will miss it")

        rows.append([v, p_in, p_out, dP, fname])
        # write incrementally so progress is never lost
        with open(OUT, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["inlet_velocity", "P_inlet", "P_outlet", "dP", "data_file"])
            w.writerows(rows)

    log("WROTE " + OUT)
    log("DONE OK")
except Exception:
    log("EXCEPTION:\n" + traceback.format_exc())
    log("DONE WITH ERROR")
