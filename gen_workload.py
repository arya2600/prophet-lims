import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# Real shapes from MIMIC-IV (aggregates only)
prof = pd.read_csv("results/hourly_profile.csv")
share = (prof.specimens / prof.specimens.sum()).values          # 24 hourly shares
tps = pd.read_csv("results/tests_per_specimen.csv")
n_vals = tps.n_tests.values
n_prob = (tps.n_specimens / tps.n_specimens.sum()).values

# Assumptions (state these in the report)
DAYS = 120
DAILY_SPECIMENS = 2000      # size of the simulated lab
WEEKEND_FACTOR = 0.6        # MIMIC can't show weekdays, so this is assumed
BATCH_PROB = 0.3            # chance of a scheduled batch on a weekday
BATCH_HOURS = (9, 18)       # batch can land any hour 09:00-17:00
BATCH_SIZE = (50, 301)      # specimens per batch

idx = pd.date_range("2026-01-01", periods=DAYS * 24, freq="h")
hr = idx.hour.values
weekend = idx.dayofweek.values >= 5

# 1. Routine samples: real daily shape + random variation
expected = DAILY_SPECIMENS * share[hr] * np.where(weekend, WEEKEND_FACTOR, 1.0)
routine = rng.poisson(expected)

# 2. Irregular scheduled batches (known in advance -> the regressor)
batch = np.zeros(len(idx), dtype=int)
for d in range(DAYS):
    day = idx[0] + pd.Timedelta(days=d)
    if day.dayofweek < 5 and rng.random() < BATCH_PROB:
        h = rng.integers(*BATCH_HOURS)
        batch[d * 24 + h] = rng.integers(*BATCH_SIZE)

# 3. Load = total tests; each sample's test count drawn from the real distribution
specimens = routine + batch
tests = np.array([rng.choice(n_vals, size=s, p=n_prob).sum() if s > 0 else 0
                  for s in specimens])

df = pd.DataFrame({"ds": idx, "routine_specimens": routine,
                   "batch_size": batch, "specimens": specimens, "y": tests})
df.to_csv("results/workload_sim.csv", index=False)
print(df.describe().round(1))
print("batches:", (batch > 0).sum())