"""Makespan/tardiness trade-off sweep on the REAL twin + full 6-cell comparison table (no torch, ~1-3 min).
  python pareto_sweep.py
Policy family  W<K>_t<w>: look only at the K earliest-deadline ready jobs (K=1 -> pure EDD order, K=99 -> unrestricted greedy),
pick the (tractor, implement, job) with lowest one-step cost 0.05*time + 0.10*fuel + w*tardiness.
If real_runs.csv (from real_validation.py) exists, Teacher FP32 / TinyA FP32 are added from it (same scenarios, same seeds)."""
import os, sys, csv, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_eval_core import VariantEnv, rollout, pol_fifo, pol_nearest

def est(env, t, i, j):
    tr, im, jb = env.tractors[t], env.impl_status[i], env.jobs[j]
    d = env.calculate_distance_km(tr["cur_lat"], tr["cur_lon"], jb["lat"], jb["lon"])
    tt = d / max(15.0, tr["road_speed_mps"] * 3.6); tf = tt * tr["road_fuel_lh"]
    oc = env.tractors_cfg[tr["name"]]["operations"].get(jb["operation"])
    sp, fl, tn = (2.5, 28.0, 0.2) if oc is None else (oc["speed_mean"], oc["fuel_mean"], oc["turning_ratio"])
    efc = (im["width_m"] * sp * 3600 / 10000) * (1 - tn); wt = jb["area_ha"] / max(0.5, efc)
    T = tt + wt; F = tf + wt * fl; comp = env.current_time_h + T
    return T, F, max(0.0, comp - jb["deadline_h"])

def make(K, w):
    def pol(env, obs, mask):
        v = [tuple(int(x) for x in a) for a in np.argwhere(mask > 0)]
        jobs = sorted({a[2] for a in v}, key=lambda j: (env.jobs[j]["deadline_h"], j))[:K]
        keep = set(jobs)
        best, bc = None, 1e18
        for a in v:
            if a[2] in keep:
                T, F, td = est(env, *a); c = 0.05 * T + 0.10 * F + w * td
                if c < bc: best, bc = a, c
        return best
    return pol

POL = {"FIFO": pol_fifo, "Nearest": pol_nearest}
for w in (0.5, 3.0):
    for K in (1, 2, 4, 8, 16, 99):
        POL["W%d_t%g" % (K, w)] = make(K, w)
SC = ("small", "medium", "large"); V = [1001, 1002, 1003, 1004, 1005]
rows = {}                       # (scale, kind) -> {policy: metrics}
t0 = time.time()
for sc in SC:
    for kind, seeds in (("fixed", [None]), ("var", V)):
        cell = {}
        for n, p in POL.items():
            rs = [rollout(VariantEnv(sc, variant_seed=s), p) for s in seeds]
            cell[n] = {k: float(np.mean([r[k] for r in rs])) for k in ("makespan_h", "fuel_l", "tardiness_h", "cost")}
        rows[(sc, kind)] = cell
        print("done %s %s [%.0fs]" % (sc, kind, time.time() - t0), flush=True)
csvp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_runs.csv")
if os.path.exists(csvp):
    data = list(csv.DictReader(open(csvp)))
    for (sc, kind), cell in rows.items():
        for pol in ("Teacher FP32", "TinyA FP32"):
            rs = [r for r in data if r["policy"] == pol and r["scale"] == sc and r["kind"] == kind]
            if rs: cell[pol] = {k: float(np.mean([float(r[k]) for r in rs])) for k in ("makespan_h", "fuel_l", "tardiness_h", "cost")}
M = ("makespan_h", "fuel_l", "tardiness_h", "cost")
for (sc, kind), cell in rows.items():
    print("\n=== %s %s ===  (* = best in column)" % (sc.upper(), kind))
    best = {m: min(c[m] for c in cell.values()) for m in M}
    for n, c in sorted(cell.items(), key=lambda x: x[1]["cost"]):
        print("  %-14s" % n + "".join("%12.1f%s" % (c[m], "*" if abs(c[m] - best[m]) < 1e-6 else " ") for m in M))
print("\n=== POOLED (mean over the 6 cells, normalised to FIFO) ===")
names = list(rows[("small", "fixed")].keys())
print("  %-14s %9s %9s %9s %9s" % ("policy", "makespan", "fuel", "tardy", "cost"))
for n in names:
    if all(n in rows[k] for k in rows):
        r = [np.mean([rows[k][n][m] / max(rows[k]["FIFO"][m], 1e-6) for k in rows]) for m in M]
        print("  %-14s %9.2f %9.2f %9.2f %9.2f" % (n, *r))
