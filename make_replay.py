import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

prof = pd.read_csv("results/hourly_profile.csv")
share = (prof.specimens / prof.specimens.sum()).values      # real MIMIC hourly shape

DAILY = 2000                 # samples per simulated weekday (same as the generator)
MIN_PER_HOUR = 5             # 1 simulated hour = 5 real minutes
SCALE = 33 / (DAILY * share.max())   # busiest routine hour -> 33 samples/s (~4 pods)
BATCH_REQ_SIZE = 10          # samples per POST /batches request
RESULT_FRACTION = 0.5        # result lookups = 50% of submissions 1 simulated hour earlier
CPU_MS_PER_TEST = 2.2        # from calibration
POD_CORES_AT_TARGET = 0.175  # 70% of the 250m request

# Test-count classes approximating the MIMIC distribution (mean ~9 tests/sample)
CLASSES = {"small": (2, 0.40), "medium": (10, 0.40), "large": (21, 0.20)}
MEAN_TESTS = sum(t * f for t, f in CLASSES.values())

PATTERNS = {
    "steady":    {},                    # normal weekday, no batches
    "burst":     {10: 200, 14: 250},    # daytime scheduled batches {hour: samples}
    "overnight": {2: 250},              # overnight batch run
}

plans, summary = {}, []
for i, (name, batches) in enumerate(PATTERNS.items()):
    rng = np.random.default_rng(100 + i)
    routine = rng.poisson(DAILY * share)                 # samples per simulated hour
    batch = np.zeros(24, dtype=int)
    for h, size in batches.items():
        batch[h] = size

    rows = []
    for h in range(24):
        sub = routine[h] * SCALE                          # routine samples per second
        prev = routine[h - 1] * SCALE                     # previous hour (h=0 uses 23:00)
        for m in range(MIN_PER_HOUR):
            row = {"minute": h * MIN_PER_HOUR + m, "sim_hour": h,
                   "routine_samples_h": int(routine[h]), "batch_samples_h": int(batch[h])}
            for cls, (tests, frac) in CLASSES.items():
                row[f"qps_{cls}"] = round(sub * frac, 2)
            row["qps_results"] = round(prev * RESULT_FRACTION, 2)
            row["qps_batches"] = round(batch[h] * SCALE / BATCH_REQ_SIZE, 2)
            samples_s = sub + row["qps_batches"] * BATCH_REQ_SIZE
            row["samples_per_s"] = round(samples_s, 2)
            row["est_pods_at_70pct"] = round(samples_s * MEAN_TESTS * CPU_MS_PER_TEST / 1000
                                             / POD_CORES_AT_TARGET, 2)
            rows.append(row)

    plan = pd.DataFrame(rows)
    plan.to_csv(f"results/replay_{name}.csv", index=False)
    plans[name] = plan
    summary.append({"pattern": name, "minutes": len(plan),
                    "peak_samples_per_s": plan.samples_per_s.max(),
                    "peak_est_pods": plan.est_pods_at_70pct.max(),
                    "min_est_pods": plan.est_pods_at_70pct.min(),
                    "total_samples": int(routine.sum() + batch.sum())})

print(pd.DataFrame(summary).to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 4))
for name, plan in plans.items():
    ax.step(plan.minute / MIN_PER_HOUR, plan.samples_per_s, where="post", label=name)
ax.axhline(7 * POD_CORES_AT_TARGET * 1000 / (MEAN_TESTS * CPU_MS_PER_TEST),
           color="red", ls="--", label="7 pods at 70% CPU (cluster max)")
ax.set_xlabel("simulated hour of day (each hour = 5 real minutes)")
ax.set_ylabel("samples per second sent")
ax.set_xticks(range(0, 25, 2))
ax.set_title("Replay plans: load sent to the LIMS API")
ax.legend()
fig.tight_layout()
fig.savefig("results/replay_plans.png", dpi=120)
print("saved results/replay_*.csv and results/replay_plans.png")