import logging
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from prophet.utilities import regressor_coefficients

logging.getLogger("cmdstanpy").disabled = True

prof = pd.read_csv("results/hourly_profile.csv")
share = (prof.specimens / prof.specimens.sum()).values
DAILY = 2000
SCALE = 33 / (DAILY * share.max())          # same as make_replay.py
MEAN_TESTS, CPU_MS_PER_TEST, POD_CORES_AT_TARGET = 9.0, 2.2, 0.175

def pods_for(samples_per_hour):
    """Real-lab samples per hour -> pods needed in the replay (70% CPU target), 1..7."""
    s = max(samples_per_hour, 0) * SCALE
    return int(min(7, max(1, math.ceil(s * MEAN_TESTS * CPU_MS_PER_TEST / 1000 / POD_CORES_AT_TARGET))))

# 1. Training history: 120 days, same generator assumptions (weekends, scheduled batches 09-17)
rng = np.random.default_rng(2026)
idx = pd.date_range("2026-01-01", periods=120 * 24, freq="h")
weekend = idx.dayofweek.values >= 5
routine = rng.poisson(DAILY * share[idx.hour.values] * np.where(weekend, 0.6, 1.0))
batch = np.zeros(len(idx), dtype=int)
for d in range(120):
    if idx[d * 24].dayofweek < 5 and rng.random() < 0.3:
        h = rng.integers(9, 18)
        batch[d * 24 + h] = rng.integers(50, 301)
hist = pd.DataFrame({"ds": idx, "y": routine + batch, "batch_size": batch})

m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=False)
m.add_seasonality(name="daily", period=1, fourier_order=12)   # more detail for the sharp 6am peak
m.add_regressor("batch_size")
m.fit(hist)
print("Learned beta:", regressor_coefficients(m)[["regressor", "coef"]].to_string(index=False))

# 2. Forecast each replay day (a Wednesday after training) with its known batch schedule
day = pd.date_range("2026-05-06", periods=24, freq="h")
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, pattern in zip(axes, ["steady", "burst", "overnight"]):
    plan = pd.read_csv(f"results/replay_{pattern}.csv")
    hourly = plan.groupby("sim_hour").first().reindex(range(24))
    sched = hourly.batch_samples_h.fillna(0).astype(int).values
    fc = m.predict(pd.DataFrame({"ds": day, "batch_size": sched}))

    needed = [int(min(7, max(1, math.ceil(v)))) for v in hourly.est_pods_at_70pct.values]
    scheduled = [pods_for(DAILY * share[h]) for h in range(24)]
    predictive = [pods_for(v) for v in fc.yhat.values]

    out = pd.DataFrame({"sim_hour": range(24), "batch_samples_h": sched,
                        "forecast_samples_h": fc.yhat.round(1).values, "pods": predictive})
    out.to_csv(f"results/forecast_{pattern}.csv", index=False)

    cmp = pd.DataFrame({"hour": range(24), "batch": sched, "needed": needed,
                        "scheduled": scheduled, "predictive": predictive})
    print(f"\n=== {pattern}: pods per simulated hour")
    print(cmp.T.to_string(header=False))

    ax.step(range(24), needed, where="post", label="needed (actual plan)", color="black")
    ax.step(range(24), scheduled, where="post", label="scheduled KEDA timetable", ls="--")
    ax.step(range(24), predictive, where="post", label="predictive (Prophet + batch)", ls=":")
    ax.set_title(pattern)
    ax.set_ylabel("pods")
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("simulated hour")
fig.tight_layout()
fig.savefig("results/forecast_vs_schedule.png", dpi=120)
print("\nsaved results/forecast_*.csv and results/forecast_vs_schedule.png")