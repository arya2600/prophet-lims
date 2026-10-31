
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
ds = pd.date_range("2026-01-01", periods=24*120, freq="h")
df = pd.DataFrame({"ds": ds})
hour = df["ds"].dt.hour
dow = df["ds"].dt.dayofweek
daily = 120 * np.exp(-((hour - 11) ** 2) / (2 * 4 ** 2))
weekly = np.where(dow < 5, 1.0, 0.4)
df["y"] = 150 + daily * weekly
print(df.head())
rng = np.random.default_rng(42)
df["batch_size"] = 0.0
is_batch = (hour == 14) & (dow < 5) & (rng.random(len(df)) < 0.4)
df.loc[is_batch, "batch_size"] = rng.integers(100, 600, is_batch.sum())
df["y"] = df["y"] + 0.6 * df["batch_size"] + rng.normal(0, 15, len(df))
print("batches:", (df["batch_size"] > 0).sum())
split = len(df) - 14 * 24
train, test = df.iloc[:split], df.iloc[split:]
print("batches in test:", (test["batch_size"] > 0).sum())

def score(name, actual, pred):
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    print(f"{name:<22} MAE={mae:.2f}  RMSE={rmse:.2f}")
    
m1 = Prophet()
m1.fit(train[["ds", "y"]])
pred1 = m1.predict(test[["ds"]])
score("plain Prophet", test["y"], pred1["yhat"])

# Prophet with scheduled batch size as an additional regressor
m2 = Prophet()
m2.add_regressor("batch_size")

m2.fit(train[["ds", "y", "batch_size"]])

pred2 = m2.predict(test[["ds", "batch_size"]])

score("Prophet + batch", test["y"], pred2["yhat"])

df_p = df.copy()
df_p["batch_size"] = rng.permutation(df_p["batch_size"].values)
train_p, test_p = df_p.iloc[:split], df_p.iloc[split:]
m3 = Prophet()
m3.add_regressor("batch_size")
m3.fit(train_p[["ds", "y", "batch_size"]])
pred3 = m3.predict(test_p[["ds", "batch_size"]])
score("Prophet + shuffled", test["y"], pred3["yhat"])

# Plot actual workload against both forecasts
n = 7 * 24

plt.figure(figsize=(12, 5))

plt.plot(
    test["ds"].iloc[-n:],
    test["y"].iloc[-n:],
    label="Actual",
    color="black"
)

plt.plot(
    test["ds"].iloc[-n:],
    pred1["yhat"].iloc[-n:],
    "--",
    label="Plain Prophet"
)

plt.plot(
    test["ds"].iloc[-n:],
    pred2["yhat"].iloc[-n:],
    label="Prophet + batch_size"
)

plt.ylabel("Requests per hour (simulated)")
plt.legend()
plt.tight_layout()
plt.savefig("forecast_comparison.png", dpi=130)
plt.close()

# Plot Prophet components, including the batch-size effect
fig = m2.plot_components(pred2)
fig.savefig("components.png", dpi=130)
plt.close(fig)

print("Saved forecast_comparison.png and components.png")

mask = test["batch_size"].values > 0
print(pred2["extra_regressors_additive"].values[mask] / test["batch_size"].values[mask])