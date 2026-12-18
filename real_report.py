"""Torch-free aggregation + printing of the real validation results."""
import numpy as np
from real_eval_core import quality_loss, abs_delta, LOWER_BETTER

METRICS = [("makespan_h", "makespan_h"), ("fuel_l", "fuel_L"), ("tardiness_h", "tardiness_h"),
           ("cost", "obj_cost"), ("completed", "completed"), ("ret", "return"),
           ("violations", "violations"), ("post_rain_lag_h", "rain_lag_h"), ("rain_cost_h", "rain_cost_h")]
LOSS_METRICS = ["makespan_h", "fuel_l", "tardiness_h", "cost", "completed", "ret", "post_rain_lag_h", "rain_cost_h"]

def _sel(runs, policy, scale=None, kind=None):
    return [r for r in runs if r["policy"] == policy and (scale is None or r["scale"] == scale) and (kind is None or r["kind"] == kind)]

def _mean(rs, m):
    v = [r.get(m, np.nan) for r in rs]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")

def _std(rs, m):
    v = [r.get(m, np.nan) for r in rs]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.std(v)) if len(v) > 1 else 0.0

def _loss(metric, a, ref):
    if np.isnan(a) or np.isnan(ref):
        return "   n/a"
    if metric == "rain_cost_h" or metric == "post_rain_lag_h":
        return "%+6.2fh" % abs_delta(metric, a, ref)          # can be ~0 or negative: absolute hours
    q = quality_loss(metric, a, ref)
    if q is None:
        return "abs%+6.1f" % abs_delta(metric, a, ref)
    return "%+6.1f%%" % (100 * q)

def make_report(runs, models, teacher, refs, resources, agree, notes):
    L = []
    P = L.append
    scales = ["small", "medium", "large"]
    P("=" * 110); P("REAL VALIDATION RESULTS  (positive loss = WORSE than reference; lower-better metrics: (x-ref)/ref, higher-better: (ref-x)/|ref|)"); P("=" * 110)
    for n in notes: P(n)

    for kind, title in (("fixed", "FIXED BENCHMARK SCENARIOS (unchanged; policies and env are deterministic => single run each)"),
                        ("var", "UNSEEN VARIANTS (mean over seeds; same variants for every policy)")):
        for sc in scales:
            P("\n--- %s | %s ---" % (title, sc.upper()))
            hdr = "%-18s" % "policy" + "".join("%13s" % h for _, h in METRICS)
            P(hdr)
            for pol in [teacher] + models + refs:
                rs = _sel(runs, pol, sc, kind)
                if not rs: continue
                row = "%-18s" % pol
                for m, _ in METRICS:
                    v = _mean(rs, m)
                    row += "%13s" % ("-" if np.isnan(v) else ("%.2f" % v))
                if kind == "var":
                    row += "   (n=%d, sd makespan %.1f)" % (len(rs), _std(rs, "makespan_h"))
                P(row)
            P("loss vs %s:" % teacher)
            for pol in models:
                rs, rt = _sel(runs, pol, sc, kind), _sel(runs, teacher, sc, kind)
                if not rs: continue
                row = "%-18s" % pol
                for m, _ in METRICS:
                    row += "%13s" % (_loss(m, _mean(rs, m), _mean(rt, m)) if m in LOSS_METRICS else "-")
                P(row)

    P("\n" + "=" * 110); P("POOLED OVER ALL SCENARIOS (fixed + variants, all scales): quality loss vs Teacher"); P("=" * 110)
    P("%-18s" % "policy" + "".join("%13s" % h for m, h in METRICS if m in LOSS_METRICS) + "   viol(total)")
    for pol in models + refs:
        rs, rt = _sel(runs, pol), _sel(runs, teacher)
        row = "%-18s" % pol
        for m in LOSS_METRICS: row += "%13s" % _loss(m, _mean(rs, m), _mean(rt, m))
        row += "   %d" % sum(r["violations"] for r in rs)
        P(row)
    P("(tardiness/rain metrics: if Teacher mean ~0 an absolute difference is shown)")

    P("\nWorst single scenario (max per-scenario objective-cost loss vs Teacher) and win-rate:")
    for pol in models:
        diffs = []
        for r in _sel(runs, pol):
            t = [x for x in _sel(runs, teacher, r["scale"], r["kind"]) if x["seed"] == r["seed"]]
            if t and t[0]["cost"] > 0: diffs.append((r["cost"] - t[0]["cost"]) / t[0]["cost"])
        if diffs:
            P("  %-18s worst %+6.1f%% | median %+6.1f%% | scenarios where Tiny cost <= Teacher: %d/%d" %
              (pol, 100 * max(diffs), 100 * float(np.median(diffs)), sum(d <= 1e-9 for d in diffs), len(diffs)))

    P("\n" + "=" * 110); P("QUANTISATION EFFECT: INT8 vs its own FP32 (positive = INT8 worse), pooled"); P("=" * 110)
    P("%-26s" % "pair" + "".join("%13s" % h for m, h in METRICS if m in LOSS_METRICS))
    for a, b in agree.get("_pairs", []):
        ra, rb = _sel(runs, a), _sel(runs, b)
        if not ra or not rb: continue
        row = "%-26s" % (b + " vs " + a)
        for m in LOSS_METRICS: row += "%13s" % _loss(m, _mean(rb, m), _mean(ra, m))
        P(row)

    P("\n" + "=" * 110); P("SECONDARY: decision agreement with Teacher on Teacher-visited non-trivial states (>=2 valid actions)"); P("=" * 110)
    for pol in models:
        a = agree.get(pol)
        if a: P("  %-18s top-1 agreement %.1f%%  (n=%d states)  |  decision flips vs own FP32: %s" %
                (pol, a["agree"], a["n"], ("%.2f%%" % a["flip"]) if a.get("flip") is not None else "-"))
    if "_teacher_diag" in agree:
        d = agree["_teacher_diag"]
        P("  Teacher diagnostics on those states: mean top-action prob %.3f, mean entropy %.3f nats, mean #valid actions %.1f" % (d["maxp"], d["ent"], d["nvalid"]))

    P("\n" + "=" * 110); P("RESOURCES (targets: flash/INT8 <= 50 KB, RAM <= 2000 KB, latency <= 5 ms; latency measured on THIS PC, 1 thread, same states for all)"); P("=" * 110)
    P("%-24s %8s %9s %9s %9s | %-16s %-16s | %10s %10s %10s" % ("model", "params", "FP32 KB", "INT8 KB", "file KB",
      "lat med/p95 MED", "lat med/p95 LRG", "RAM ref LRG", "RAM ref MED", "RAM eff LRG"))
    for pol, r in resources.items():
        def g(k, f="%.1f"): return (f % r[k]) if r.get(k) is not None else "-"
        P("%-24s %8s %9s %9s %9s | %-16s %-16s | %10s %10s %10s" % (pol, g("params", "%d"), g("fp32_kb"), g("int8_kb"), g("file_kb"),
          ("%s/%s" % (g("lat_med_med", "%.2f"), g("lat_p95_med", "%.2f"))), ("%s/%s" % (g("lat_med_lrg", "%.2f"), g("lat_p95_lrg", "%.2f"))),
          g("ram_ref_lrg", "%.0f"), g("ram_ref_med", "%.0f"), g("ram_eff_lrg", "%.0f")))
    P("RAM = weights + peak activation buffers, analytic (KB). 'ref' = repo forward (materialises [Nt,Ni,Nj,3H] triplets); 'eff' = exact factorised scoring of valid actions only.")
    return "\n".join(L)

if __name__ == "__main__":     # synthetic smoke test of the report code
    rng = np.random.default_rng(0); runs = []
    for pol, k in (("Teacher FP32", 1.0), ("TinyA FP32", 1.03), ("TinyA INT8", 1.035), ("FIFO", 1.4)):
        for sc, base in (("small", 40), ("medium", 230), ("large", 670)):
            for kind, seed in (("fixed", 0), ("var", 1001), ("var", 1002)):
                mk = base * k * rng.uniform(0.97, 1.03)
                runs.append(dict(policy=pol, scale=sc, kind=kind, seed=seed, makespan_h=mk, fuel_l=mk * 60, tardiness_h=0.0 if sc == "small" else mk * 0.5,
                                 completed=30, total_jobs=30, violations=0, cost=mk * 3, ret=-mk * 2, post_rain_lag_h=1.0, rain_cost_h=2.0 if sc != "small" else float("nan")))
    res = {"Teacher FP32": dict(params=117186, fp32_kb=468.7, int8_kb=None, lat_med_med=3.1, lat_p95_med=4.0, lat_med_lrg=9.0, lat_p95_lrg=11.0, ram_ref_lrg=16000, ram_ref_med=6600, ram_eff_lrg=None)}
    print(make_report(runs, ["TinyA FP32", "TinyA INT8"], "Teacher FP32", ["FIFO"], res,
                      {"TinyA FP32": dict(agree=88.0, n=500, flip=None), "TinyA INT8": dict(agree=87.5, n=500, flip=1.0), "_pairs": [("TinyA FP32", "TinyA INT8")],
                       "_teacher_diag": dict(maxp=0.9, ent=0.3, nvalid=11.0)}, ["note: smoke test"]))
