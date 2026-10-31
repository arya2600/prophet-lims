import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error

WINDOW_DAYS = 120

# Load the hourly series; hours with no specimens become 0
raw = pd.read_csv("results/mimic_hourly_series.csv", parse_dates=["ds"])
full = raw.set_index("ds").asfreq("h", fill_value=0).reset_index()

# Take a 120-day window from the middle of the data
start = full.ds.iloc[len(full) // 2].normalize()
win = full[(full.ds >= start) & (full.ds < start + pd.Timedelta(days=WINDOW_DAYS))]
win = win[["ds", "specimens"]].rename(columns={"specimens": "y"}).reset_index(drop=True)
print("window:", win.ds.min(), "to", win.ds.max(), "|", len(win), "hours")

def scores(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    nz = y > 0                                   # MAPE can't divide by zero hours
    return {"RMSE": np.sqrt(mean_squared_error(y, yhat)),
            "MAE": mean_absolute_error(y, yhat),
            "MAPE_%": np.mean(np.abs((y[nz] - yhat[nz]) / y[nz])) * 100}

rows = []
naive = win.y.shift(24)                          # baseline: same hour yesterday

for frac in (0.8, 0.6):
    n = int(len(win) * frac)
    train, test = win.iloc[:n], win.iloc[n:]
    split = f"{round(frac*100)}/{round((1-frac)*100)}"

    m = Prophet(daily_seasonality=True, weekly_seasonality=True,
                yearly_seasonality=False)
    m.fit(train)
    fin = m.predict(train[["ds"]])               # in-sample
    fout = m.predict(test[["ds"]])               # out-of-sample

    rows.append({"split": split, "model": "Prophet", "sample": "in",  **scores(train.y, fin.yhat)})
    rows.append({"split": split, "model": "Prophet", "sample": "out", **scores(test.y, fout.yhat)})
    rows.append({"split": split, "model": "Naive (yesterday)", "sample": "in",
                 **scores(train.y.iloc[24:], naive.iloc[24:n])})
    rows.append({"split": split, "model": "Naive (yesterday)", "sample": "out",
                 **scores(test.y, naive.iloc[n:])})

    if frac == 0.8:                              # two plots, pmdarima layout
        fig, ax = plt.subplots(2, 1, figsize=(12, 8))
        ax[0].plot(train.ds, train.y, alpha=0.6, label="actual (train)")
        ax[0].scatter(train.ds, fin.yhat, alpha=0.3, marker="x", s=6, label="in-sample prediction")
        ax[0].fill_between(train.ds, fin.yhat_lower, fin.yhat_upper, alpha=0.1, color="b")
        ax[0].set_title("MIMIC-IV specimens/hour: actual train samples vs. in-sample predictions")
        ax[0].legend()

        last = train.iloc[-7 * 24:]
        ax[1].plot(last.ds, last.y, alpha=0.6, label="actual (train, last 7 days)")
        ax[1].scatter(test.ds, test.y, alpha=0.5, marker="x", s=8, label="actual (test)")
        ax[1].plot(test.ds, fout.yhat, color="orange", label="forecast")
        ax[1].fill_between(test.ds, fout.yhat_lower, fout.yhat_upper, alpha=0.1, color="b")
        ax[1].set_title("MIMIC-IV specimens/hour: actual test samples vs. forecasts (80/20)")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig("results/mimic_insample_outsample.png", dpi=120)
        plt.close(fig)

res = pd.DataFrame(rows).round(2)
res.to_csv("results/mimic_8020_metrics.csv", index=False)
print(res.to_string(index=False))