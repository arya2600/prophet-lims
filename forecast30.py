import logging
import numpy as np
import pandas as pd
import holidays
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error

logging.getLogger("cmdstanpy").disabled = True

# Real MIMIC-IV shapes (aggregates only)
prof = pd.read_csv("results/hourly_profile.csv")
share = (prof.specimens / prof.specimens.sum()).values
tps = pd.read_csv("results/tests_per_specimen.csv")
n_vals = tps.n_tests.values
n_prob = (tps.n_specimens / tps.n_specimens.sum()).values

# Settings (state these as assumptions in the report)
DAYS_TRAIN, DAYS_FUTURE = 120, 30
DAYS = DAYS_TRAIN + DAYS_FUTURE
DAILY, WEEKEND, HOLIDAY = 2000, 0.6, 0.5      # holiday = half load
BATCH_PROB, BATCH_HOURS, BATCH_SIZE = 0.3, (9, 18), (50, 301)

# 1. Generate 150 days on a real calendar, with Irish public holidays
rng = np.random.default_rng(42)
idx = pd.date_range("2026-01-01", periods=DAYS * 24, freq="h")
ie = holidays.country_holidays("IE", years=[2026])
is_hol = np.array([d in ie for d in idx.date])
weekend = idx.dayofweek.values >= 5
factor = np.where(is_hol, HOLIDAY, np.where(weekend, WEEKEND, 1.0))
routine = rng.poisson(DAILY * share[idx.hour.values] * factor)

batch = np.zeros(len(idx), dtype=int)
for d in range(DAYS):
    day = idx[d * 24]
    if day.dayofweek < 5 and day.date() not in ie and rng.random() < BATCH_PROB:
        h = rng.integers(*BATCH_HOURS)
        size = rng.integers(*BATCH_SIZE)
        batch[d * 24 + h] = size

spec = routine + batch
y = np.array([rng.choice(n_vals, size=s, p=n_prob).sum() if s > 0 else 0 for s in spec])
df = pd.DataFrame({"ds": idx, "batch_size": batch, "y": y, "holiday": is_hol})

train = df.iloc[:DAYS_TRAIN * 24].copy()
test = df.iloc[DAYS_TRAIN * 24:].copy()
print("Train:", train.ds.min().date(), "to", train.ds.max().date())
print("Forecast:", test.ds.min().date(), "to", test.ds.max().date(), f"({len(test)} hours)")
print("Irish holidays used:", [(str(d), n) for d, n in sorted(ie.items())
                               if idx[0].date() <= d <= idx[-1].date()])

# 2. All Irish public holidays as ONE shared effect
hol_df = pd.DataFrame({"holiday": "ie_public_holiday",
                       "ds": pd.to_datetime([str(d) for d in ie.keys()]),
                       "lower_window": 0, "upper_window": 0})

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

models = {"plain": (False, None),
          "plain + IE (per-holiday)": (False, "country"),
          "plain + IE (shared effect)": (False, "shared"),
          "batch": (True, None),
          "batch + IE (per-holiday)": (True, "country"),
          "batch + IE (shared effect)": (True, "shared")}

rows, fits = [], {}
hol_mask = test.holiday.values
for name, (use_batch, hol) in models.items():
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False,
                holidays=hol_df if hol == "shared" else None)
    if hol == "country":
        m.add_country_holidays(country_name="IE")
    if use_batch:
        m.add_regressor("batch_size")
    cols = ["ds", "y"] + (["batch_size"] if use_batch else [])
    m.fit(train[cols])

    future = m.make_future_dataframe(periods=DAYS_FUTURE * 24, freq="h", include_history=False)
    if use_batch:
        future["batch_size"] = test["batch_size"].values      # schedule known in advance
    fin = m.predict(train[cols])
    fout = m.predict(future)
    yhat_out = fout.yhat.clip(lower=0).values                  # load can't be negative

    rows.append({"model": name,
                 "RMSE_in": rmse(train.y, fin.yhat.clip(lower=0)),
                 "RMSE_next30d": rmse(test.y, yhat_out),
                 "MAE_next30d": mean_absolute_error(test.y, yhat_out),
                 "RMSE_on_holiday": rmse(test.y[hol_mask], yhat_out[hol_mask])})
    fits[name] = (m, fout)

res = pd.DataFrame(rows).round(2)
res.to_csv("results/forecast30_metrics.csv", index=False)
print(res.to_string(index=False))

# 3. Plots for the full model
m, fout = fits["batch + IE (shared effect)"]
fig, ax = plt.subplots(figsize=(13, 5))
last = train.iloc[-7 * 24:]
ax.plot(last.ds, last.y, alpha=0.6, label="actual (last 7 training days)")
ax.scatter(test.ds, test.y, s=6, alpha=0.5, marker="x", label="actual (next 30 days)")
ax.plot(fout.ds, fout.yhat.clip(lower=0), color="orange",
        label="30-day forecast (batch + IE shared holiday effect)")
ax.fill_between(fout.ds, fout.yhat_lower.clip(lower=0), fout.yhat_upper, alpha=0.1, color="b")
for d in sorted(set(test.ds[test.holiday].dt.normalize())):
    ax.axvspan(d, d + pd.Timedelta(days=1), color="green", alpha=0.15, label="Irish public holiday")
ax.set_title("30-day future forecast (1-30 May 2026), tests per hour")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("results/forecast30.png", dpi=120)

fig2 = m.plot_components(fout)
fig2.savefig("results/forecast30_components.png", dpi=120)
print("saved results/forecast30.png and results/forecast30_components.png")