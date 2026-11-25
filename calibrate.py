"""Measure the real per-pod capacity from the experiment runs and write
recalibrated replay plans.

Usage (with the Prometheus port-forward running on localhost:9090):
    python calibrate.py                # prints the measured capacity
    python calibrate.py --write        # also writes results/replay_<pattern>_recal.csv

The original plans assumed one pod handles about 8-9 specimens/s at 70% of its
250m CPU request. This script measures CPU-seconds per specimen from the runs
and recomputes the pods needed per minute with the measured capacity.
"""
import csv
import json
import math
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

PROM = "http://localhost:9090/api/v1/"
CPU_REQUEST = 0.25      # cores requested per pod
TARGET = 0.70           # CPU target of all scalers
MAX_PODS = 6
STEP = 300              # 5-minute windows (one simulated hour)


def q_range(expr, start, end, step=STEP):
    url = PROM + "query_range?" + urllib.parse.urlencode(
        {"query": expr, "start": start, "end": end, "step": step})
    res = json.load(urllib.request.urlopen(url))["data"]["result"]
    if not res:
        return np.array([])
    return np.array([float(v) for _, v in res[0]["values"]])


CPU = ('sum(rate(container_cpu_usage_seconds_total{namespace="lims",'
       'pod=~"lims-api.*",container!="",container!="POD"}[5m]))')
SPECIMENS = ('(sum(rate(http_server_requests_seconds_count{uri="/samples"}[5m])) or vector(0))'
             ' + 10 * (sum(rate(http_server_requests_seconds_count{uri="/batches"}[5m])) or vector(0))')

runs = list(csv.DictReader(open("results/runs.csv")))
rows = []
for r in runs:
    if r["status"] != "ok":
        continue
    start, end = int(r["replay_start"]) + STEP, int(r["replay_end"])
    cpu = q_range(CPU, start, end)
    spec = q_range(SPECIMENS, start, end)
    n = min(len(cpu), len(spec))
    if n == 0:
        print(f"{r['run_id']}: no data")
        continue
    cpu, spec = cpu[:n], spec[:n]
    busy = spec > 1                      # ignore near-idle windows
    cpu_per_spec = cpu[busy].sum() / spec[busy].sum()
    cap = TARGET * CPU_REQUEST / cpu_per_spec
    rows.append({"run": r["run_id"], "pattern": r["pattern"],
                 "cpu_ms_per_specimen": round(1000 * cpu_per_spec, 2),
                 "capacity_specimens_per_s": round(cap, 2)})

df = pd.DataFrame(rows)
print(df.to_string(index=False))
c = float(df["capacity_specimens_per_s"].median())
print(f"\nMeasured capacity per pod at {int(TARGET*100)}% CPU: {c:.2f} specimens/s (median of runs)")
df.to_csv("results/calibration.csv", index=False)

if "--write" in sys.argv:
    for p in ["steady", "burst", "overnight"]:
        plan = pd.read_csv(f"results/replay_{p}.csv")
        old = plan["est_pods_at_70pct"].copy()
        plan["est_pods_at_70pct"] = [
            min(MAX_PODS, max(1, math.ceil(x / c))) for x in plan["samples_per_s"]]
        plan.to_csv(f"results/replay_{p}_recal.csv", index=False)
        changed = int((plan["est_pods_at_70pct"] != old).sum())
        print(f"{p}: wrote results/replay_{p}_recal.csv "
              f"({changed} of {len(plan)} minutes changed, "
              f"old max {old.max()} -> new max {plan['est_pods_at_70pct'].max()})")