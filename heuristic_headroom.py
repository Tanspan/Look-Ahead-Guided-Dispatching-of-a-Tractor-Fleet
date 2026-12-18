"""Heuristic headroom check on the REAL twin (no torch, ~2-5 min).  python heuristic_headroom.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_eval_core import VariantEnv, rollout, pol_fifo, pol_nearest

def est(env, t, i, j):
    tr, im, jb = env.tractors[t], env.impl_status[i], env.jobs[j]
    d = env.calculate_distance_km(tr["cur_lat"], tr["cur_lon"], jb["lat"], jb["lon"])
    tt = d / max(15.0, tr["road_speed_mps"]*3.6); tf = tt*tr["road_fuel_lh"]
    oc = env.tractors_cfg[tr["name"]]["operations"].get(jb["operation"])
    sp, fl, tn = (2.5, 28.0, 0.2) if oc is None else (oc["speed_mean"], oc["fuel_mean"], oc["turning_ratio"])
    efc = (im["width_m"]*sp*3600/10000)*(1-tn); wt = jb["area_ha"]/max(0.5, efc)
    T = tt+wt; F = tf+wt*fl; comp = env.current_time_h+T
    return T, F, comp, max(0.0, comp-jb["deadline_h"])
def cost(e): T,F,c,td = e; return 0.05*T+0.10*F+0.5*td

def make(job_rule, ta_rule):
    def pol(env, obs, mask):
        v = [tuple(int(x) for x in a) for a in np.argwhere(mask > 0)]
        jobs = sorted({a[2] for a in v})
        if job_rule == "edd": j = min(jobs, key=lambda j: (env.jobs[j]["deadline_h"], j))
        else: j = None
        cand = [a for a in v if j is None or a[2] == j]
        key = (lambda a: est(env,*a)[2]) if ta_rule=="ect" else (lambda a: cost(est(env,*a)))
        return min(cand, key=key)
    return pol
POL = {"FIFO": pol_fifo, "Nearest": pol_nearest, "EDD+ECT": make("edd","ect"), "EDD+cost": make("edd","cost"), "Greedy-cost": make(None,"cost")}
import argparse, time
ap = argparse.ArgumentParser()
ap.add_argument("--scales", nargs="+", default=["small", "medium", "large"])
ap.add_argument("--variants", type=int, default=5)
ap.add_argument("--policies", nargs="+", default=list(POL))
a = ap.parse_args()
t0 = time.time()
for scale in a.scales:
    for kind, seeds in (("fixed", [None]), ("var", [1000 + k for k in range(1, a.variants + 1)])):
        print("\n%s %s" % (scale, kind), flush=True)
        for n in a.policies:
            rs = [rollout(VariantEnv(scale, variant_seed=s), POL[n]) for s in seeds]
            m = lambda k: np.mean([r[k] for r in rs])
            print("  %-12s make %8.1f  fuel %8.0f  tard %9.1f  cost %9.1f   [%.0fs]" % (n, m("makespan_h"), m("fuel_l"), m("tardiness_h"), m("cost"), time.time() - t0), flush=True)
