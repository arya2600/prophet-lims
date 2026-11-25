"""Paired statistical test of registration latency between strategies.

Usage (with the Prometheus port-forward running on localhost:9090):
    pip install scipy
    python stats_test.py

For each pattern, p95 latency of POST /samples is taken every 15 s of the
replay, for each strategy. Because all runs replay the same plan, samples are
paired by their time offset from the replay start. The Wilcoxon signed-rank
test compares predictive with HPA and with scheduled, over the whole day and
over the batch hours only.

Caveat for the report: consecutive 15 s points overlap (1-minute rate
windows), so they are not fully independent and p-values are approximate.
"""
import csv
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROM = "http://localhost:9090/api/v1/"
STEP = 15
MIN_PER_HOUR = 5
BATCH_HOURS = {"steady": [], "burst": [10, 14], "overnight": [2]}
P95 = ('histogram_quantile(0.95, sum by (le) '
       '(rate(http_server_requests_seconds_bucket{uri="/samples"}[1m]))) * 1000')


def p95_series(start, end):
    url = PROM + "query_range?" + urllib.parse.urlencode(
        {"query": P95, "start": start + 60, "end": end, "step": STEP})
    res = json.load(urllib.request.urlopen(url))["data"]["result"]
    vals = {int(float(t)) - start: float(v) for t, v in res[0]["values"]} if res else {}
    offsets = range(60, end - start + 1, STEP)
    return pd.Series([vals.get(o, np.nan) for o in offsets], index=list(offsets))


runs = [r for r in csv.DictReader(open("results/runs.csv")) if r["status"] == "ok"]
data = {}
for r in runs:
    s, e = int(r["replay_start"]), int(r["replay_end"])
    data[(r["pattern"], r["strategy"])] = p95_series(s, e)

rows = []
for pattern, hours in BATCH_HOURS.items():
    windows = {"whole day": None}
    if hours:
        # the batch hour plus the hour after it, in seconds from replay start
        windows["batch hours"] = [(h * MIN_PER_HOUR * 60, (h + 2) * MIN_PER_HOUR * 60) for h in hours]
    for other in ["hpa", "scheduled"]:
        a, b = data.get((pattern, "predictive")), data.get((pattern, other))
        if a is None or b is None:
            continue
        for wname, spans in windows.items():
            df = pd.DataFrame({"pred": a, "other": b}).dropna()
            if spans:
                keep = np.zeros(len(df), bool)
                for lo, hi in spans:
                    keep |= (df.index >= lo) & (df.index < hi)
                df = df[keep]
            if len(df) < 10:
                continue
            diff = df["pred"] - df["other"]
            stat, p = wilcoxon(df["pred"], df["other"])
            rows.append({"pattern": pattern, "window": wname,
                         "comparison": f"predictive vs {other}",
                         "n": len(df),
                         "median_pred_ms": round(df["pred"].median(), 1),
                         "median_other_ms": round(df["other"].median(), 1),
                         "median_diff_ms": round(diff.median(), 1),
                         "p_value": f"{p:.4f}"})

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("results/stats_test.csv", index=False)
print("\nsaved results/stats_test.csv  (negative median_diff = predictive faster)")