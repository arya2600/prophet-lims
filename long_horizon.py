import logging
import numpy as np
import pandas as pd
import holidays
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error

logging.getLogger("cmdstanpy").disabled = True

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def run(name, tag, df, country, regressors, train_end, alt_country=None):
    train = df[df.ds < train_end].reset_index(drop=True)
    test = df[df.ds >= train_end].reset_index(drop=True)
    years = sorted(set(df.ds.dt.year))
    hol_dates = pd.to_datetime([str(d) for d in holidays.country_holidays(country, years=years).keys()])
    test_hol = test.ds.isin(hol_dates).values
    print(f"\n{name}: train {train.ds.min().date()} to {train.ds.max().date()}, "
          f"forecast {test.ds.min().date()} to {test.ds.max().date()} ({len(test)} days), "
          f"{test_hol.sum()} {country} holidays in forecast year")

    # Model configurations: (holiday country or None, seasonality mode)
    configs = {"no holidays (multiplicative)": (None, "multiplicative"),
               f"{country} holidays (multiplicative)": (country, "multiplicative"),
               f"{country} holidays (additive)": (country, "additive")}
    if alt_country:
        configs[f"{alt_country} holidays (multiplicative) - mismatch check"] = (alt_country, "multiplicative")

    rows, main = [], None
    for cname, (hol_country, mode) in configs.items():
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                    interval_width=0.95, seasonality_mode=mode)
        if hol_country:
            m.add_country_holidays(country_name=hol_country)
        for r in regressors:
            m.add_regressor(r, mode="additive")          # batches add samples
        m.fit(train[["ds", "y"] + regressors])

        fut = m.make_future_dataframe(periods=len(test), freq="D", include_history=True)
        for r in regressors:
            fut[r] = df[r].values                        # schedule known in advance
        fc = m.predict(fut)
        f_in = fc.yhat.iloc[:len(train)].clip(lower=0).values
        f_out = fc.yhat.iloc[len(train):].clip(lower=0).values
        rows.append({"dataset": name, "model": cname,
                     "RMSE_in": rmse(train.y, f_in),
                     "RMSE_next_year": rmse(test.y, f_out),
                     "MAE_next_year": mean_absolute_error(test.y, f_out),
                     "MAPE_next_year_%": float(np.mean(np.abs((test.y.values - f_out) / test.y.values)) * 100),
                     "RMSE_on_holidays": (rmse(test.y.values[test_hol], f_out[test_hol])
                                          if test_hol.any() else np.nan)})
        if hol_country == country and mode == "multiplicative":
            main = (m, fc)

    # Plots for the professor's configuration (matching-country holidays + multiplicative)
    m, fc = main
    fig, ax = plt.subplots(figsize=(14, 5))
    recent = train.iloc[-180:]
    ax.plot(recent.ds, recent.y, alpha=0.6, label="actual (last 6 months of training)")
    ax.scatter(test.ds, test.y, s=8, alpha=0.6, label="actual (forecast year)")
    f = fc.iloc[len(train):]
    ax.plot(f.ds, f.yhat.clip(lower=0), color="orange", label="forecast (next 12 months)")
    ax.fill_between(f.ds, f.yhat_lower.clip(lower=0), f.yhat_upper, alpha=0.12, color="b", label="95% interval")
    for d in hol_dates[(hol_dates >= recent.ds.min()) & (hol_dates <= test.ds.max())]:
        ax.axvline(d, color="green", alpha=0.35, lw=1)
    ax.plot([], [], color="green", alpha=0.35, label=f"{country} public holiday")
    ax.set_title(f"{name}: 12-month forecast, daily totals ({country} holidays, multiplicative)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"results/long_{tag}_forecast.png", dpi=120)
    m.plot_components(fc).savefig(f"results/long_{tag}_components.png", dpi=120)
    return rows

all_rows = []

# ---- A. Real MIMIC-IV data (US hospital): US holidays, plus Irish holidays as a mismatch check ----
mh = pd.read_csv("results/mimic_hourly_series.csv", parse_dates=["ds"])
md = mh.set_index("ds").specimens.resample("D").sum().reset_index().rename(columns={"specimens": "y"})
md = md[(md.ds >= "2160-01-01") & (md.ds < "2164-01-01")].reset_index(drop=True)
# MIMIC's shifted years 2160-2163 are beyond the holidays library's range.
# 2008-2011 has an identical calendar (same weekdays and leap years), so relabel the years.
md["ds"] = md.ds - pd.DateOffset(years=152)
all_rows += run("MIMIC-IV (US hospital)", "mimic_us", md, "US", [],
                pd.Timestamp("2011-01-01"), alt_country="IE")

# ---- B. Generated LIMS workload on an Irish calendar with Irish holidays ----
prof_tps = pd.read_csv("results/tests_per_specimen.csv")
n_vals = prof_tps.n_tests.values
n_prob = (prof_tps.n_specimens / prof_tps.n_specimens.sum()).values
rng = np.random.default_rng(7)
days = pd.date_range("2022-01-01", "2025-12-31", freq="D")
ie_dates = pd.to_datetime([str(d) for d in holidays.country_holidays("IE", years=range(2022, 2026)).keys()])
is_hol = days.isin(ie_dates)
weekend = days.dayofweek >= 5
factor = np.where(is_hol, 0.5, np.where(weekend, 0.6, 1.0))      # holiday = half load (assumption)
routine = rng.poisson(2000 * factor)
batch = np.where(~weekend & ~is_hol & (rng.random(len(days)) < 0.3), rng.integers(50, 301, len(days)), 0)
spec = routine + batch
y = np.array([rng.choice(n_vals, size=s, p=n_prob).sum() for s in spec])
gd = pd.DataFrame({"ds": days, "y": y, "batch_size": batch})
all_rows += run("Generated LIMS (Irish calendar)", "generated_ie", gd, "IE", ["batch_size"],
                pd.Timestamp("2025-01-01"))

res = pd.DataFrame(all_rows).round(2)
res.to_csv("results/long_horizon_metrics.csv", index=False)
print("\n" + res.to_string(index=False))
print("\nsaved results/long_*_forecast.png, results/long_*_components.png, results/long_horizon_metrics.csv")