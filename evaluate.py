import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

logging.getLogger("cmdstanpy").disabled = True

df = pd.read_csv("results/workload_sim.csv", parse_dates=["ds"])
TEST_H = 14 * 24                                   # last 14 days = test
train, test = df.iloc[:-TEST_H].copy(), df.iloc[-TEST_H:].copy()
n = len(train)
print("batches in train:", (train.batch_size > 0).sum(),
      "| batches in test:", (test.batch_size > 0).sum())

# Placebo: same batch numbers, shuffled into random hours
rng = np.random.default_rng(0)
train["batch_shuffled"] = rng.permutation(train.batch_size.values)
test["batch_shuffled"] = rng.permutation(test.batch_size.values)

def scores(y, yhat):
    rmse = np.sqrt(mean_squared_error(y, yhat))
    mape = mean_absolute_percentage_error(y, yhat) * 100
    return round(rmse, 2), round(mape, 2)

models = {"plain": None, "batch": "batch_size", "placebo": "batch_shuffled"}
rows = []

for name, reg in models.items():
    cols = ["ds", "y"] + ([reg] if reg else [])
    m = Prophet(daily_seasonality=True, weekly_seasonality=True,
                yearly_seasonality=False)
    if reg:
        m.add_regressor(reg)
    m.fit(train[cols])
    
    if reg:
        from prophet.utilities import regressor_coefficients
        print(name, regressor_coefficients(m)[["regressor", "coef"]].to_string(index=False))

    fin = m.predict(train[cols])     # in-sample
    fout = m.predict(test[cols])     # out-of-sample

    rmse_in, mape_in = scores(train.y, fin.yhat)
    rmse_out, mape_out = scores(test.y, fout.yhat)
    rows.append([name, rmse_in, mape_in, rmse_out, mape_out])

    fig, ax = plt.subplots(2, 1, figsize=(12, 8))
    ax[0].plot(train.ds, train.y, alpha=0.6, label="actual (train)")
    ax[0].scatter(train.ds, fin.yhat, alpha=0.3, marker="x", s=8, label="in-sample prediction")
    ax[0].fill_between(train.ds, fin.yhat_lower, fin.yhat_upper, alpha=0.1, color="b")
    ax[0].set_title(f"{name}: actual train samples vs. in-sample predictions")
    ax[0].legend()

    last = train.iloc[-7 * 24:]
    ax[1].plot(last.ds, last.y, alpha=0.6, label="actual (train, last 7 days)")
    ax[1].scatter(test.ds, test.y, alpha=0.5, marker="x", s=10, label="actual (test)")
    ax[1].plot(test.ds, fout.yhat, color="orange", label="forecast")
    ax[1].fill_between(test.ds, fout.yhat_lower, fout.yhat_upper, alpha=0.1, color="b")
    ax[1].set_title(f"{name}: actual test samples vs. forecasts")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"results/fit_{name}.png", dpi=120)
    plt.close(fig)

# Baseline: same hour yesterday
naive = df.y.shift(24)
rmse_in, mape_in = scores(train.y.iloc[24:], naive.iloc[24:n])
rmse_out, mape_out = scores(test.y, naive.iloc[n:])
rows.append(["naive", rmse_in, mape_in, rmse_out, mape_out])

res = pd.DataFrame(rows, columns=["model", "RMSE_in", "MAPE_in_%", "RMSE_out", "MAPE_out_%"])
res.to_csv("results/metrics.csv", index=False)
print(res.to_string(index=False))