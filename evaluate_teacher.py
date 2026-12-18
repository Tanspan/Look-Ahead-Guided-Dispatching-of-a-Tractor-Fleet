import os
import csv
import random
import torch

from src.environment import AgriculturalFleetEnv
from src.models.teacher_rgat import TeacherRGAT

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(BASE, "src", "models_saved", "teacher_rgat.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained Teacher
teacher = TeacherRGAT(hidden_dim=96).to(device)
teacher.load_state_dict(torch.load(MODEL, map_location=device))
teacher.eval()

def get_valid_actions(env):
    mask = env.get_action_mask()
    actions = []

    for t in range(env.n_tractors):
        for i in range(env.n_implements):
            for j in range(env.n_jobs):
                if mask[t, i, j] == 1:
                    actions.append((t, i, j))

    return actions


def choose_action(env, method):
    valid = get_valid_actions(env)

    if not valid:
        return None

    if method == "Teacher":
        obs = env.get_observation()

        with torch.no_grad():
            action, _, _ = teacher.get_action(
                obs,
                obs["action_mask"],
                deterministic=True
            )

        return action

    if method == "Random":
        return random.choice(valid)

    if method == "FIFO":
        return min(valid, key=lambda x: x[2])

    if method == "EDD":
        return min(
            valid,
            key=lambda x: env.jobs[x[2]]["deadline_h"]
        )

    if method == "Nearest":
        def distance(a):
            t, i, j = a
            tr = env.tractors[t]
            job = env.jobs[j]
            return env.calculate_distance_km(
                tr["cur_lat"],
                tr["cur_lon"],
                job["lat"],
                job["lon"]
            )

        return min(valid, key=distance)


def evaluate(method, scale, seed=42):
    env = AgriculturalFleetEnv(
        scenario_scale=scale,
        seed=seed
    )

    done = False
    steps = 0

    while not done and steps < 5000:
        action = choose_action(env, method)

        obs, reward, done, info = env.step(action)

        steps += 1

    return {
        "method": method,
        "scale": scale,
        "makespan_h": env.current_time_h,
        "fuel_l": env.total_fuel_liters,
        "tardiness_h": env.total_tardiness_h,
        "violations": env.constraint_violations,
        "completed": sum(j["completed"] for j in env.jobs),
        "total_jobs": len(env.jobs),
    }


methods = [
    "Teacher",
    "Random",
    "FIFO",
    "EDD",
    "Nearest"
]

scales = [
    "small",
    "medium",
    "large"
]

results = []

print("\n" + "=" * 75)
print("TELE-HGRL TEACHER BENCHMARK")
print("=" * 75)
print(f"Device: {device}")

for scale in scales:

    print(f"\n--- {scale.upper()} SCENARIO ---")

    for method in methods:

        # Random gets multiple runs
        repeats = 5 if method == "Random" else 1

        vals = []

        for r in range(repeats):
            random.seed(1000 + r)

            result = evaluate(
                method,
                scale,
                seed=42
            )

            vals.append(result)

        avg = {
            "method": method,
            "scale": scale,
            "makespan_h": sum(x["makespan_h"] for x in vals) / len(vals),
            "fuel_l": sum(x["fuel_l"] for x in vals) / len(vals),
            "tardiness_h": sum(x["tardiness_h"] for x in vals) / len(vals),
            "violations": sum(x["violations"] for x in vals) / len(vals),
            "completed": vals[-1]["completed"],
            "total_jobs": vals[-1]["total_jobs"],
        }

        results.append(avg)

        print(
            f"{method:8s} | "
            f"Makespan: {avg['makespan_h']:8.2f} h | "
            f"Fuel: {avg['fuel_l']:9.2f} L | "
            f"Tardiness: {avg['tardiness_h']:8.2f} h | "
            f"Violations: {avg['violations']:.1f}"
        )


# Save CSV
out = os.path.join(BASE, "teacher_benchmark_results.csv")

with open(out, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "method",
            "scale",
            "makespan_h",
            "fuel_l",
            "tardiness_h",
            "violations",
            "completed",
            "total_jobs"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 75)
print(f"Results saved to:\n{out}")
print("=" * 75)