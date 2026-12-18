"""Torch-free evaluation core for the REAL Fendt-grounded scheduling env (src/environment.py).
Scenarios: the 3 fixed benchmark scenarios are used UNCHANGED. Extra 'unseen variants' are generated
from fixed seeds (field order + area jitter + rain-window shift) and are identical for every policy."""
import time, math
import numpy as np
from src.environment import AgriculturalFleetEnv

class VariantEnv(AgriculturalFleetEnv):
    def __init__(self, scale, variant_seed=None, no_rain=False):
        self.variant_seed = variant_seed
        self.force_no_rain = no_rain
        super().__init__(scenario_scale=scale, seed=42)

    def setup_scenario(self):
        if self.variant_seed is not None:
            rng = np.random.default_rng(self.variant_seed)
            f = [dict(x) for x in self.twin["fields"]]
            order = rng.permutation(len(f))
            f = [f[i] for i in order]
            for x in f:
                x["area_ha"] = round(float(x["area_ha"] * rng.uniform(0.75, 1.25)), 1)
            self.twin["fields"] = f
        super().setup_scenario()
        if self.force_no_rain:
            self.has_rain_disruption = False

    def reset(self):
        super().reset()
        if self.variant_seed is not None and self.has_rain_disruption:
            off = float(np.random.default_rng(self.variant_seed + 7).uniform(-6.0, 10.0))
            self.rain_intervals = [(a + off, b + off) for a, b in self.rain_intervals]
        return self.get_observation()

def rollout(env, policy, record=None, max_steps=6000):
    """policy(env, obs, mask) -> (t,i,j) or None. Returns metric dict."""
    env.reset()
    done, steps, ret, cost = False, 0, 0.0, 0.0
    dispatch_t, n_dispatch = [], 0
    while not done and steps < max_steps:
        obs = env.get_observation()
        mask = obs["action_mask"]
        if mask.sum() == 0:
            act = None
        else:
            act = policy(env, obs, mask)
        if act is not None:
            dispatch_t.append(env.current_time_h)
            if record is not None:
                record.append((obs, mask.copy(), act))
        _, r, done, info = env.step(act)
        steps += 1
        if act is not None:
            n_dispatch += 1
            ret += r
            if "fuel_l" in info:
                cost += 0.05 * (info["transit_h"] + info["work_h"]) + 0.10 * info["fuel_l"] + 0.50 * info["tardiness_h"]
    lags = []
    for (a, b) in env.rain_intervals:
        end = b + 3.0
        later = [t for t in dispatch_t if t >= end]
        if later and end < env.current_time_h:
            lags.append(min(later) - end)
    in_rain = sum(1 for t in dispatch_t if any(a <= t <= b + 3.0 for a, b in env.rain_intervals))
    return dict(makespan_h=env.current_time_h, fuel_l=env.total_fuel_liters, tardiness_h=env.total_tardiness_h,
                completed=sum(j["completed"] for j in env.jobs), total_jobs=len(env.jobs),
                violations=env.constraint_violations + in_rain, cost=cost, ret=ret,
                post_rain_lag_h=float(np.mean(lags)) if lags else 0.0, steps=steps)

# ---- reference heuristics (context only) ----
def pol_fifo(env, obs, mask):
    v = np.argwhere(mask > 0)
    return tuple(int(x) for x in min(v, key=lambda x: x[2]))

def pol_nearest(env, obs, mask):
    v = np.argwhere(mask > 0)
    def d(a):
        t, i, j = a; tr, jb = env.tractors[t], env.jobs[j]
        return env.calculate_distance_km(tr["cur_lat"], tr["cur_lon"], jb["lat"], jb["lon"])
    return tuple(int(x) for x in min(v, key=d))

# ---- quality loss: positive = Tiny WORSE than Teacher ----
LOWER_BETTER = {"makespan_h", "fuel_l", "tardiness_h", "cost", "violations", "post_rain_lag_h", "rain_cost_h"}
HIGHER_BETTER = {"completed", "ret"}

def quality_loss(metric, tiny, teacher):
    """returns relative loss (fraction) or None if teacher≈0 (then use absolute difference)."""
    if abs(teacher) < 1e-9:
        return None
    if metric in LOWER_BETTER:
        return (tiny - teacher) / abs(teacher)
    return (teacher - tiny) / abs(teacher)

def abs_delta(metric, tiny, teacher):
    return (tiny - teacher) if metric in LOWER_BETTER else (teacher - tiny)

if __name__ == "__main__":      # torch-free smoke test with heuristics
    for scale in ("small", "medium", "large"):
        e = VariantEnv(scale)
        t0 = time.time(); r = rollout(e, pol_fifo)
        e2 = VariantEnv(scale, variant_seed=1001); r2 = rollout(e2, pol_nearest)
        e3 = VariantEnv(scale, no_rain=True); r3 = rollout(e3, pol_fifo)
        print(scale, "fixed FIFO", {k: round(v, 1) for k, v in r.items()}, "%.1fs" % (time.time() - t0))
        print("   variant1001 Nearest", {k: round(v, 1) for k, v in r2.items()})
        print("   no-rain FIFO makespan %.1f (rain cost %.1f h)" % (r3["makespan_h"], r["makespan_h"] - r3["makespan_h"]))
