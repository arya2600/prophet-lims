import sys
import math
import datetime as dt
import pandas as pd

# Usage: python make_scheduled_keda.py HH:MM   (replay start time, Irish local time)
START = sys.argv[1]
LEAD_MIN = 1               # switch on 1 real minute (~12 simulated minutes) early
MIN_PER_HOUR = 5           # 1 simulated hour = 5 real minutes

# Same assumptions as make_replay.py (regular daily pattern, no batches)
prof = pd.read_csv("results/hourly_profile.csv")
share = (prof.specimens / prof.specimens.sum()).values
DAILY = 2000
SCALE = 33 / (DAILY * share.max())
MEAN_TESTS, CPU_MS_PER_TEST, POD_CORES_AT_TARGET = 9.0, 2.2, 0.175

h0, m0 = map(int, START.split(":"))
t0 = dt.datetime(2000, 1, 1, h0, m0)

rows, triggers = [], ""
for h in range(24):
    samples_s = DAILY * share[h] * SCALE
    pods = min(7, max(1, math.ceil(samples_s * MEAN_TESTS * CPU_MS_PER_TEST / 1000 / POD_CORES_AT_TARGET)))
    s = t0 + dt.timedelta(minutes=h * MIN_PER_HOUR - LEAD_MIN)
    e = t0 + dt.timedelta(minutes=(h + 1) * MIN_PER_HOUR)
    rows.append({"sim_hour": h, "expected_samples_per_s": round(samples_s, 1), "pods": pods,
                 "window": f"{s:%H:%M}-{e:%H:%M}"})
    if pods > 1:                                   # min is 1 anyway
        triggers += f"""    - type: cron
      metadata:
        timezone: Europe/Dublin
        start: "{s.minute} {s.hour} * * *"
        end: "{e.minute} {e.hour} * * *"
        desiredReplicas: "{pods}"
"""

yaml = f"""apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: lims-api-scheduled
  namespace: lims
spec:
  scaleTargetRef:
    name: lims-api
  pollingInterval: 15
  minReplicaCount: 1
  maxReplicaCount: 6
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 0
        scaleDown:
          stabilizationWindowSeconds: 60
  triggers:
    - type: cpu
      metricType: Utilization
      metadata:
        value: "70"
{triggers}"""

open("k8s/scalers/keda-scheduled.yaml", "w").write(yaml)
print(pd.DataFrame(rows).to_string(index=False))
print(f"\nSaved k8s/scalers/keda-scheduled.yaml for a replay starting at {START}")