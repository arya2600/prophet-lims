import sys, logging
import numpy as np
import pandas as pd
from prophet import Prophet
logging.getLogger("cmdstanpy").disabled = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "results/mimic_hourly_series.csv"
START = sys.argv[1] if len(sys.argv) > 1 else "2160-01-01"
BASE = pd.Timestamp("2008-01-01")

raw = pd.read_csv(SRC)
raw["ts"] = pd.to_datetime(raw.iloc[:, 0])
ycol = "y" if "y" in raw.columns else raw.select_dtypes("number").columns[0]
daily = raw.set_index("ts")[ycol].resample("D").sum()

wd = daily.groupby(daily.index.dayofweek).sum()
wd = (100 * wd / wd.sum()).round(2)
wd.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print("Share of specimens by weekday (shifted dates), % - a flat 14.29 means no weekly pattern:")
print(wd.to_string())

start = pd.Timestamp(START)
win = daily[(daily.index >= start) & (daily.index < start + pd.Timedelta(days=4 * 365 + 1))]
df = pd.DataFrame({"ds": BASE + (win.index - start), "y": win.values})
print(f"\nWindow {win.index[0].date()} .. {win.index[-1].date()} re-based to {df.ds.iloc[0].date()} .. {df.ds.iloc[-1].date()}, {len(df)} days")

train = df[df.ds < "2011-01-01"]
test = df[df.ds >= "2011-01-01"]

def build(yearly, holidays):
    m = Prophet(yearly_seasonality=yearly, weekly_seasonality=True, daily_seasonality=False,
                interval_width=0.95, seasonality_mode="multiplicative")
    if holidays:
        m.add_country_holidays(country_name="US")
    m.add_seasonality(name="weekly", period=7, fourier_order=3)
    return m

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

rows, keep = [], None
for name, yearly, hol in [("weekly only", False, False),
                          ("weekly + yearly", True, False),
                          ("weekly + yearly + US holidays", True, True)]:
    m = build(yearly, hol)
    m.fit(train)
    fc = m.predict(df[["ds"]])
    fin = fc[fc.ds < "2011-01-01"].yhat.values
    fout = fc[fc.ds >= "2011-01-01"].yhat.values
    rows.append({"model": name,
                 "RMSE_in": round(rmse(train.y, fin), 2),
                 "RMSE_next_year": round(rmse(test.y, fout), 2),
                 "MAPE_next_year_%": round(100 * np.mean(np.abs((test.y.values - fout) / test.y.values)), 2)})
    if name == "weekly + yearly":
        keep = (m, fc)

res = pd.DataFrame(rows)
print("\n" + res.to_string(index=False))
res.to_csv("results/mimic_yearly_metrics.csv", index=False)

m, fc = keep
m.plot_components(fc).savefig("results/mimic_yearly_components.png", dpi=120)
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(df.ds, df.y, ".", ms=3, alpha=0.5, label="actual")
ax.plot(fc.ds, fc.yhat, color="orange", label="forecast (weekly + yearly)")
ax.axvline(pd.Timestamp("2011-01-01"), color="grey", ls="--", label="train | test")
ax.set_title("MIMIC-IV re-based to 1 Jan 2008: daily specimens, yearly seasonality")
ax.legend()
fig.tight_layout()
fig.savefig("results/mimic_yearly_forecast.png", dpi=120)
print("\nSaved results/mimic_yearly_metrics.csv, mimic_yearly_components.png, mimic_yearly_forecast.png")