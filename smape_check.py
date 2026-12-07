"""Adds MAE, MAPE and sMAPE (overall and in batch hours) to the batch-regressor test.
Same data, split and models as evaluate.py. Run from the repo root."""
import logging, sys
import numpy as np, pandas as pd
from prophet import Prophet
logging.getLogger("cmdstanpy").disabled = True
df = pd.read_csv("results/workload_sim.csv", parse_dates=["ds"])
TEST_H = 14*24
train, test = df.iloc[:-TEST_H].copy(), df.iloc[-TEST_H:].copy()
rng = np.random.default_rng(0)
train["batch_shuffled"] = rng.permutation(train.batch_size.values)
test["batch_shuffled"] = rng.permutation(test.batch_size.values)
def smape(y, f): y, f = np.asarray(y), np.asarray(f); return 100*np.mean(2*np.abs(f-y)/(np.abs(y)+np.abs(f)))
def rmse(y,f): return np.sqrt(np.mean((np.asarray(y)-np.asarray(f))**2))
def mae(y,f): return np.mean(np.abs(np.asarray(y)-np.asarray(f)))
def mape(y,f): y,f=np.asarray(y),np.asarray(f); return 100*np.mean(np.abs((y-f)/y))
for name, reg in {"plain":None,"batch":"batch_size","placebo":"batch_shuffled"}.items():
    cols=["ds","y"]+([reg] if reg else [])
    m=Prophet(daily_seasonality=True,weekly_seasonality=True,yearly_seasonality=False)
    if reg: m.add_regressor(reg)
    m.fit(train[cols]); f=m.predict(test[cols]).yhat.values
    bm = test.batch_size.values>0
    print(f"{name:8s} RMSE={rmse(test.y,f):.2f} MAE={mae(test.y,f):.2f} MAPE={mape(test.y,f):.2f} sMAPE={smape(test.y,f):.2f} | batch-hours RMSE={rmse(test.y[bm],f[bm]):.1f} sMAPE={smape(test.y[bm],f[bm]):.1f}")