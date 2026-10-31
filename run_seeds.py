import logging
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_squared_error

logging.getLogger("cmdstanpy").disabled = True

prof = pd.read_csv("results/hourly_profile.csv")
share = (prof.specimens / prof.specimens.sum()).values
tps = pd.read_csv("results/tests_per_specimen.csv")
n_vals = tps.n_tests.values
n_prob = (tps.n_specimens / tps.n_specimens.sum()).values

DAYS, DAILY, WEEKEND = 120, 2000, 0.6
BATCH_PROB, BATCH_HOURS, BATCH_SIZE = 0.3, (9, 18), (50, 301)
TEST_H = 14 * 24
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]

def generate(seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=DAYS * 24, freq="h")
    weekend = idx.dayofweek.values >= 5
    routine = rng.poisson(DAILY * share[idx.hour.values] * np.where(weekend, WEEKEND, 1.0))
    batch = np.zeros(len(idx), dtype=int)
    for d in range(DAYS):
        if idx[d * 24].dayofweek < 5 and rng.random() < BATCH_PROB:
            h = rng.integers(*BATCH_HOURS)
            size = rng.integers(*BATCH_SIZE)
            batch[d * 24 + h] = size
    spec = routine + batch
    y = np.array([rng.choice(n_vals, size=s, p=n_prob).sum() if s > 0 else 0 for s in spec])
    return pd.DataFrame({"ds": idx, "batch_size": batch, "y": y})

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

def run(df):
    train, test = df.iloc[:-TEST_H].copy(), df.iloc[-TEST_H:].copy()
    r = np.random.default_rng(0)
    train["batch_shuffled"] = r.permutation(train.batch_size.values)
    test["batch_shuffled"] = r.permutation(test.batch_size.values)
    out = {"test_batches": int((test.batch_size > 0).sum())}
    for name, reg in {"plain": None, "batch": "batch_size", "placebo": "batch_shuffled"}.items():
        cols = ["ds", "y"] + ([reg] if reg else [])
        m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
        if reg:
            m.add_regressor(reg)
        m.fit(train[cols])
        out[f"{name}_in"] = rmse(train.y, m.predict(train[cols]).yhat)
        out[f"{name}_out"] = rmse(test.y, m.predict(test[cols]).yhat)
    naive = df.y.shift(24)
    out["naive_out"] = rmse(test.y, naive.iloc[len(train):])
    return out

rows = []
for s in SEEDS:
    print("running seed", s)
    rows.append({"seed": s, **run(generate(s))})

res = pd.DataFrame(rows)
res["gain_%"] = 100 * (1 - res.batch_out / res.plain_out)
res.round(2).to_csv("results/seeds_metrics.csv", index=False)
print(res.round(1).to_string(index=False))
print("\nSummary across seeds:")
print(res.drop(columns="seed").agg(["mean", "std", "min", "max"]).round(1).to_string())