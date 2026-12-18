"""REAL validation: actual Teacher (TeacherRGAT) -> actual student class (TinyHGRL) -> INT8, evaluated in the
actual Fendt-grounded AgriculturalFleetEnv. Run from the project root:  python real_validation.py
No synthetic generator / synthetic expert is used anywhere."""
import os, sys, time, csv, copy, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src.models.teacher_rgat import TeacherRGAT
from src.models.tiny_hgrl import TinyHGRL, quantize_tiny_model
from real_eval_core import VariantEnv, rollout, pol_fifo, pol_nearest
from real_report import make_report

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default=os.path.join(HERE, "src", "models_saved", "teacher_rgat.pt"))
ap.add_argument("--variants", type=int, default=5)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--reuse", action="store_true", help="reuse saved students if present")
ap.add_argument("--targets_kb", type=float, nargs=2, default=[38.7, 54.1], help="INT8 payload budgets of student A and B")
ap.add_argument("--n0", type=int, default=24); ap.add_argument("--n1", type=int, default=12)
ap.add_argument("--e0", type=int, default=8); ap.add_argument("--e1", type=int, default=5)
ap.add_argument("--rounds", type=int, default=2)
a = ap.parse_args()
if a.quick:
    a.variants, a.n0, a.n1, a.e0, a.e1, a.rounds = 2, 6, 3, 3, 2, 1
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
SAVE = os.path.join(HERE, "src", "models_saved")
os.makedirs(SAVE, exist_ok=True)
T0 = time.time()
def log(*s): print("[%6.0fs]" % (time.time() - T0), *s, flush=True)

# ------------------------------------------------------------------ teacher
sd = torch.load(a.teacher, map_location="cpu")
HT = sd["job_enc.0.weight"].shape[0]
teacher = TeacherRGAT(hidden_dim=HT); teacher.load_state_dict(sd); teacher.eval()
t_total = sum(p.numel() for p in teacher.parameters())
t_actor = t_total - sum(p.numel() for p in teacher.critic_head.parameters())
log("Teacher loaded: hidden=%d params=%d (actor-only %d) from %s" % (HT, t_total, t_actor, a.teacher))

# ------------------------------------------------------------------ student sizing
def payload_bytes(H):        # INT8: 1B/weight, 4B/bias, 4B scale per weight tensor (6 tensors)
    return (17 * H + 4 * H * H) + 4 * (4 * H + 1) + 4 * 6
def pick_H(kb): return min(range(8, 220), key=lambda h: abs(payload_bytes(h) - kb * 1000))
HA, HB = pick_H(a.targets_kb[0]), pick_H(a.targets_kb[1])
log("Student A: hidden=%d (INT8 payload %.1f KB)   Student B: hidden=%d (%.1f KB)" % (HA, payload_bytes(HA) / 1000, HB, payload_bytes(HB) / 1000))

def deploy_modules(m): return [m.job_enc, m.tractor_enc, m.impl_enc, m.rel_msg_pass.W_shared, m.actor_head[0], m.actor_head[2]]
def deploy_stats(m):         # actor-only, excludes critic head and the unused attn_vec
    pay, par = 0, 0
    for l in deploy_modules(m):
        pay += l.weight.numel() + 4; par += l.weight.numel()
        if l.bias is not None: pay += 4 * l.bias.numel(); par += l.bias.numel()
    return pay, par
def make_deploy(student):
    m = copy.deepcopy(student).cpu().eval(); m.critic_head = nn.Identity(); return m
@torch.no_grad()
def fake_quant(m):
    q = copy.deepcopy(m)
    for l in deploy_modules(q):
        s = l.weight.abs().max().clamp(min=1e-8) / 127.0
        l.weight.copy_(torch.round(l.weight / s).clamp(-127, 127) * s)
    return q

# ------------------------------------------------------------------ distillation on REAL env states (medium = Teacher's training scenario)
def collect(teacher_m, student_m, n_ep, seed0, eps):
    data = []
    for ep in range(n_ep):
        env = VariantEnv("medium", variant_seed=seed0 + ep); env.reset()
        done, steps = False, 0
        while not done and steps < 2000:
            obs = env.get_observation(); mask = obs["action_mask"]; steps += 1
            if mask.sum() == 0:
                _, _, done, _ = env.step(None); continue
            with torch.no_grad():
                tl, _ = teacher_m(obs, mask)
                probs = F.softmax(tl.reshape(-1), -1).cpu().numpy()
            if int((mask > 0).sum()) >= 2:
                data.append((obs["job_nodes"].copy(), obs["tractor_nodes"].copy(), obs["impl_nodes"].copy(), mask.astype(np.uint8), probs.astype(np.float32)))
            if student_m is not None:
                with torch.no_grad(): act = student_m.get_action(obs, mask, deterministic=True)[0]
            elif np.random.rand() < eps:
                v = np.argwhere(mask > 0); act = tuple(int(x) for x in v[np.random.randint(len(v))])
            else:
                act = tuple(int(x) for x in np.unravel_index(int(np.argmax(probs)), mask.shape))
            _, _, done, _ = env.step(act)
    return data

def train(student, data, epochs, tag, lr=1e-3, bs=16):
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    total = max(1, epochs * ((len(data) + bs - 1) // bs)); step = [0]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))) * 0.95 + 0.05)
    student.train()
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(len(data)); kl_sum, agree = 0.0, 0; opt.zero_grad()
        for k, idx in enumerate(perm):
            jn, tn, im, mk, pr = data[idx]
            logits, _ = student(dict(job_nodes=jn, tractor_nodes=tn, impl_nodes=im), mk)
            logp = F.log_softmax(logits.reshape(-1), -1)
            tp = torch.as_tensor(pr, device=logp.device)
            loss = F.kl_div(logp, tp, reduction="sum")
            (loss / bs).backward(); kl_sum += loss.item(); agree += int(torch.argmax(logp).item() == int(np.argmax(pr)))
            if (k + 1) % bs == 0 or k == len(perm) - 1:
                nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step(); sched.step(); step[0] += 1; opt.zero_grad()
        log("  %s ep %d/%d  KL %.4f  top1-agree(train) %.1f%%  (n=%d)" % (tag, ep, epochs, kl_sum / len(data), 100.0 * agree / len(data), len(data)))
    student.eval()

teacher.to(dev)
students = {}
paths = {n: os.path.join(SAVE, "real_tiny%s_fp32.pt" % n) for n in "AB"}
if a.reuse and all(os.path.exists(p) for p in paths.values()):
    for n, H in (("A", HA), ("B", HB)):
        s = TinyHGRL(hidden_dim=H); s.load_state_dict(torch.load(paths[n], map_location="cpu")); students[n] = s.eval()
    log("Reused saved students.")
else:
    log("Collecting Teacher-labelled states from REAL medium-scale env (train variants, seeds 1..)")
    data0 = collect(teacher, None, a.n0, seed0=1, eps=0.15)
    log("  %d non-trivial states" % len(data0))
    for n, H in (("A", HA), ("B", HB)):
        log("Distilling Tiny%s (hidden=%d)" % (n, H))
        s = TinyHGRL(hidden_dim=H).to(dev); data = list(data0)
        train(s, data, a.e0, "Tiny%s r0" % n)
        for r in range(a.rounds):
            s.eval(); data += collect(teacher, s, a.n1, seed0=100 + 50 * r, eps=0.0)
            train(s, data, a.e1, "Tiny%s DAgger%d" % (n, r + 1))
        s = s.cpu().eval(); torch.save(s.state_dict(), paths[n]); students[n] = s
teacher = teacher.cpu().eval()
torch.set_num_threads(1)

# ------------------------------------------------------------------ deploy variants
models, dep_fp32 = {}, {}
sample_env = VariantEnv("medium"); sample_obs = sample_env.get_observation(); sample_mask = sample_obs["action_mask"]
resources = {}
models["Teacher FP32"] = teacher
for n, H in (("A", HA), ("B", HB)):
    d = make_deploy(students[n]); dep_fp32[n] = d
    models["Tiny%s FP32" % n] = d
    models["Tiny%s INT8-sim" % n] = fake_quant(d)
    try:
        q = quantize_tiny_model(copy.deepcopy(d))
        with torch.no_grad(): q.get_action(sample_obs, sample_mask, deterministic=True)
        models["Tiny%s INT8-dyn" % n] = q
        tmp = os.path.join(HERE, "_tmp_q.pt"); torch.save(q.state_dict(), tmp); resources["Tiny%s INT8-dyn" % n] = dict(file_kb=os.path.getsize(tmp) / 1000.0); os.remove(tmp)
    except Exception as e:
        log("!! dynamic INT8 failed for Tiny%s (%s) -> using INT8-sim only" % (n, repr(e)[:120]))
MODEL_ORDER = [k for k in models if k != "Teacher FP32"]
def model_policy(m):
    def f(env, obs, mask):
        with torch.no_grad(): return m.get_action(obs, mask, deterministic=True)[0]
    return f
POLICIES = {k: model_policy(v) for k, v in models.items()}
POLICIES["FIFO"] = pol_fifo; POLICIES["Nearest"] = pol_nearest
REFS = ["FIFO", "Nearest"]

# ------------------------------------------------------------------ exact memory-efficient scoring (same function, no triplet tensor)
@torch.no_grad()
def tiny_eff(m, obs, mask):
    jx, tx, ix = (torch.as_tensor(obs[k], dtype=torch.float32) for k in ("job_nodes", "tractor_nodes", "impl_nodes"))
    h_j, h_t, h_i = F.relu(m.job_enc(jx)), F.relu(m.tractor_enc(tx)), F.relu(m.impl_enc(ix))
    h_i = F.relu(h_i + m.rel_msg_pass(h_j, h_i)); h_t = F.relu(h_t + m.rel_msg_pass(h_i, h_t))
    H = h_t.shape[1]; W0, b0 = m.actor_head[0].weight, m.actor_head[0].bias
    idx = np.argwhere(mask > 0)
    if len(idx) == 0: return None, None
    t, i, j = (torch.as_tensor(idx[:, c]) for c in range(3))
    z = F.relu((h_t @ W0[:, :H].t())[t] + (h_i @ W0[:, H:2 * H].t())[i] + (h_j @ W0[:, 2 * H:].t())[j] + b0)
    lg = m.actor_head[2](z).squeeze(-1)
    return tuple(int(x) for x in idx[int(torch.argmax(lg))]), lg
EFF = {"Tiny%s FP32 (eff)" % n: (lambda env, obs, mask, d=dep_fp32[n]: tiny_eff(d, obs, mask)[0]) for n in "AB"}

# ------------------------------------------------------------------ evaluation
scenarios = [("fixed", s, 0) for s in ("small", "medium", "large")]
for s in ("small", "medium", "large"):
    scenarios += [("var", s, 1000 + k) for k in range(1, a.variants + 1)]
runs, teacher_states = [], {}
for ki, (kind, sc, seed) in enumerate(scenarios):
    for pname, pol in POLICIES.items():
        rec = [] if pname == "Teacher FP32" else None
        env = VariantEnv(sc, variant_seed=(None if kind == "fixed" else seed))
        r = rollout(env, pol, record=rec)
        if sc != "small":
            env2 = VariantEnv(sc, variant_seed=(None if kind == "fixed" else seed), no_rain=True)
            r["rain_cost_h"] = r["makespan_h"] - rollout(env2, pol)["makespan_h"]
        else:
            r["rain_cost_h"] = float("nan")
        r.update(policy=pname, scale=sc, kind=kind, seed=seed); runs.append(r)
        if rec is not None: teacher_states[(kind, sc, seed)] = rec
    log("scenario %d/%d done: %s %s %s" % (ki + 1, len(scenarios), kind, sc, seed))

# ------------------------------------------------------------------ secondary: agreement / INT8 flips on Teacher-visited states
states = [(o, m, act) for rec in teacher_states.values() for (o, m, act) in rec if (m > 0).sum() >= 2]
if len(states) > 1200: states = [states[i] for i in np.linspace(0, len(states) - 1, 1200).astype(int)]
NV = max(int((m > 0).sum()) for o, m, _ in states)
assert deploy_stats(dep_fp32['A'])[0] == payload_bytes(HA), (deploy_stats(dep_fp32['A'])[0], payload_bytes(HA))
def acts(m): return [m.get_action(o, mk, deterministic=True)[0] for o, mk, _ in states]
agree = {"_pairs": []}
with torch.no_grad():
    ref_acts = {k: acts(models[k]) for k in MODEL_ORDER}
    for k in MODEL_ORDER:
        ag = 100.0 * np.mean([x == s[2] for x, s in zip(ref_acts[k], states)])
        base = k.replace("INT8-dyn", "FP32").replace("INT8-sim", "FP32")
        flip = None if k == base else 100.0 * np.mean([x != y for x, y in zip(ref_acts[k], ref_acts[base])])
        agree[k] = dict(agree=float(ag), n=len(states), flip=flip)
        if k != base: agree["_pairs"].append((base, k))
    ps, es, ns = [], [], []
    for o, mk, _ in states[:300]:
        p = F.softmax(teacher(o, mk)[0].reshape(-1), -1)
        ps.append(float(p.max())); es.append(float(-(p * torch.log(p + 1e-12)).sum())); ns.append(float((mk > 0).sum()))
    agree["_teacher_diag"] = dict(maxp=float(np.mean(ps)), ent=float(np.mean(es)), nvalid=float(np.mean(ns)))
    # equivalence of efficient scoring (same function?)
    for n in "AB":
        d = dep_fp32[n]; same, mx = 0, 0.0
        for o, mk, _ in states[:150]:
            act, lg = tiny_eff(d, o, mk); ref = d(o, mk)[0][torch.as_tensor(mk > 0)]
            same += int(act == d.get_action(o, mk, deterministic=True)[0]); mx = max(mx, float((ref - lg).abs().max()))
        log("Efficient-scoring equivalence Tiny%s: same action %d/150, max |logit diff| %.2e" % (n, same, mx))

# ------------------------------------------------------------------ resources
def bench(fn, sts, reps=3):
    ts = []
    for _ in range(reps):
        for o, mk in sts:
            t0 = time.perf_counter(); fn(None, o, mk); ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))
def pick(sc, n=100):
    rec = teacher_states[("fixed", sc, 0)]; st = [(o, m) for o, m, _ in rec]
    return [st[i] for i in np.linspace(0, len(st) - 1, min(n, len(st))).astype(int)]
st_med, st_lrg = pick("medium"), pick("large")
def dims(sc): return {"medium": (125, 3, 9), "large": (300, 3, 9)}[sc]
def ram(sc, H, teacher_style=False, eff=False, weights_kb=0.0, nv=None):
    Nj, Nt, Ni = dims(sc); Ntij = Nt * Ni * Nj
    node = (Nj + Nt + Ni) * H * 4 * 4 + (Ni * Nj + Nt * Ni) * 8 + (Nj * 7 + Nt * 5 + Ni * 4) * 4
    if eff: return weights_kb + (node + (nv or 60) * H * 4 * 3 + Ntij) / 1000
    per = (3 * H + 2 * H + 2 * H) * 4 if teacher_style else (3 * H + H + H) * 4
    return weights_kb + (node + Ntij * per + Ntij) / 1000

resources["Teacher FP32"] = dict(params=t_actor, fp32_kb=t_actor * 4 / 1000)
for n, H in (("A", HA), ("B", HB)):
    pay, par = deploy_stats(dep_fp32[n])
    for k in ("Tiny%s FP32" % n, "Tiny%s INT8-sim" % n, "Tiny%s INT8-dyn" % n, "Tiny%s FP32 (eff)" % n):
        if k in models or k.endswith("(eff)"):
            resources.setdefault(k, {}); resources[k].update(params=par, fp32_kb=par * 4 / 1000, int8_kb=pay / 1000)
bench_pols = {"Teacher FP32": POLICIES["Teacher FP32"]}
for n in "AB":
    for k in ("Tiny%s FP32" % n, "Tiny%s INT8-dyn" % n):
        if k in POLICIES: bench_pols[k] = POLICIES[k]
    bench_pols["Tiny%s FP32 (eff)" % n] = EFF["Tiny%s FP32 (eff)" % n]
for k, fn in bench_pols.items():
    m1, p1 = bench(fn, st_med); m2, p2 = bench(fn, st_lrg)
    resources.setdefault(k, {}).update(lat_med_med=m1, lat_p95_med=p1, lat_med_lrg=m2, lat_p95_lrg=p2)
tkb = t_actor * 4 / 1000
resources["Teacher FP32"].update(ram_ref_lrg=ram("large", HT, True, weights_kb=tkb), ram_ref_med=ram("medium", HT, True, weights_kb=tkb))
for n, H in (("A", HA), ("B", HB)):
    pay = resources["Tiny%s FP32" % n]["int8_kb"]; fkb = resources["Tiny%s FP32" % n]["fp32_kb"]
    resources["Tiny%s FP32" % n].update(ram_ref_lrg=ram("large", H, weights_kb=fkb), ram_ref_med=ram("medium", H, weights_kb=fkb))
    resources["Tiny%s FP32 (eff)" % n].update(ram_eff_lrg=ram("large", H, eff=True, weights_kb=fkb, nv=NV))
    k = "Tiny%s INT8-sim" % n
    if k in resources: resources[k].update(ram_ref_lrg=ram("large", H, weights_kb=pay), ram_ref_med=ram("medium", H, weights_kb=pay),
                                           ram_eff_lrg=ram("large", H, eff=True, weights_kb=pay, nv=NV))
    k = "Tiny%s INT8-dyn" % n      # + int8 copy of the triplet tensor created by dynamic quantisation
    if k in resources: resources[k].update(ram_ref_lrg=ram("large", H, weights_kb=pay) + 3 * 9 * 300 * 3 * H / 1000,
                                           ram_ref_med=ram("medium", H, weights_kb=pay) + 3 * 9 * 125 * 3 * H / 1000,
                                           ram_eff_lrg=ram("large", H, eff=True, weights_kb=pay, nv=NV))

notes = ["Teacher: %s (hidden=%d). Students: real TinyHGRL class. Tiny A hidden=%d (INT8 payload %.1f KB), Tiny B hidden=%d (%.1f KB)." %
         (os.path.basename(a.teacher), HT, HA, payload_bytes(HA) / 1000, HB, payload_bytes(HB) / 1000),
         "Distillation data: real medium-scale env, train-variant seeds 1..150 (disjoint from eval seeds 1001+). Teacher trained on medium only => small/large = unseen scales for BOTH models.",
         "Fixed scenarios are the unchanged benchmark scenarios. Variants (field order, area +-25%, rain-window shift) are fixed-seed and identical for all policies. rain_cost_h = makespan(with rain) - makespan(same scenario, no rain)."]
rep = make_report(runs, MODEL_ORDER, "Teacher FP32", REFS, resources, agree, notes)
print("\n" + rep)
with open(os.path.join(HERE, "real_summary.txt"), "w", encoding="utf-8") as f: f.write(rep)
keys = ["policy", "scale", "kind", "seed", "makespan_h", "fuel_l", "tardiness_h", "completed", "total_jobs", "violations", "cost", "ret", "post_rain_lag_h", "rain_cost_h", "steps"]
with open(os.path.join(HERE, "real_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows([{k: r.get(k) for k in keys} for r in runs])
log("DONE. Send me real_summary.txt (and the console lines starting with [ ... ] about KL / dynamic INT8).")
