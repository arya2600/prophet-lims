import json
import math
import sys
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Usage: python analyse_runs.py [runs.csv] [output folder]
RUNS = sys.argv[1] if len(sys.argv) > 1 else "results/runs.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
PROM = "http://localhost:9090"            # via kubectl port-forward
STEP = 15                                 # seconds (Prometheus scrape interval)
MAX_PODS = 6
SEC_PER_SIM_HOUR = 300
# SLA thresholds per endpoint (ms) - starting values, confirm from low-load p95
SLA_MS = {"/samples": 1000, "/batches": 2000, "/results/{sampleId}": 200}
# Cost assumption: a pod reserves 250m of a 2-vCPU D2s_v4 node
NODE_EUR_PER_HOUR = 0.10
POD_SHARE = 0.25 / 2
URI_RE = "/samples|/batches|/results.*"

def prom(path, params):
    url = f"{PROM}/api/v1/{path}?" + urllib.parse.urlencode(params)
    return json.load(urllib.request.urlopen(url))["data"]["result"]

def series(expr, start, end):
    res = prom("query_range", {"query": expr, "start": start, "end": end, "step": STEP})
    if not res:
        return pd.Series(dtype=float)
    return pd.Series([float(v[1]) for v in res[0]["values"]], index=[float(v[0]) for v in res[0]["values"]])

def buckets_at(expr, t):
    """Histogram buckets per uri: {uri: [(le, cumulative_count), ...]}"""
    out = {}
    for r in prom("query", {"query": expr, "time": t}):
        le = float("inf") if r["metric"]["le"] == "+Inf" else float(r["metric"]["le"])
        out.setdefault(r["metric"]["uri"], []).append((le, float(r["value"][1])))
    return {u: sorted(b) for u, b in out.items()}

def p_quantile(b, q):
    total = b[-1][1]
    if total <= 0:
        return np.nan
    prev_le, prev_c = 0.0, 0.0
    for le, c in b:
        if c >= q * total:
            if math.isinf(le):
                return prev_le
            return prev_le + (le - prev_le) * (q * total - prev_c) / max(c - prev_c, 1e-9)
        prev_le, prev_c = le, c
    return prev_le

def within(b, threshold_s):
    total = b[-1][1]
    ok = max([c for le, c in b if le <= threshold_s], default=0.0)
    return ok, total

def needed_per_minute(pattern):
    plan = pd.read_csv(f"results/replay_{pattern}{os.environ.get('PLAN_SUFFIX', '')}.csv")
    return np.clip(np.ceil(plan.est_pods_at_70pct.values), 1, MAX_PODS).astype(int)

def lag_metrics(rep, start, need):
    ups, downs = [], []
    prev = np.concatenate(([1], need[:-1]))                 # every run starts from 1 pod
    changes = [m for m in range(len(need)) if need[m] != prev[m]] + [len(need)]
    for i, m in enumerate(changes[:-1]):
        te, tend, target = start + 60 * m, start + 60 * changes[i + 1], need[m]
        w = rep[(rep.index >= te) & (rep.index < tend)]
        if w.empty:
            continue
        if need[m] > prev[m]:                                  # scale-up needed
            hit = w[w >= target]
            ups.append(0.0 if w.iloc[0] >= target else (hit.index[0] - te if not hit.empty else tend - te))
        else:                                                  # scale-down possible
            hit = w[w <= target]
            downs.append(0.0 if w.iloc[0] <= target else (hit.index[0] - te if not hit.empty else tend - te))
    return ups, downs

runs = pd.read_csv(RUNS)
runs = runs[runs.status == "ok"]
rows, timeseries = [], {}
for _, r in runs.iterrows():
    start, end = float(r.replay_start), float(r.replay_end)
    dur = int(end - start)
    sel = 'namespace="lims",deployment="lims-api"'
    rep = series(f'kube_deployment_status_replicas_available{{{sel}}}', start, end)
    p95 = series(f'histogram_quantile(0.95, sum by (le) (rate(http_server_requests_seconds_bucket{{namespace="lims",uri="/samples"}}[1m])))', start, end)
    need = needed_per_minute(r.pattern)
    need_t = pd.Series([need[min(int((t - start) // 60), len(need) - 1)] for t in rep.index], index=rep.index)

    b = buckets_at(f'sum by (le, uri) (increase(http_server_requests_seconds_bucket{{namespace="lims",uri=~"{URI_RE}"}}[{dur}s]))', end)
    errors = prom("query", {"query": f'sum(increase(http_server_requests_seconds_count{{namespace="lims",uri=~"{URI_RE}",status=~"5.."}}[{dur}s]))', "time": end})
    ups, downs = lag_metrics(rep, start, need)

    row = {"run": r.run_id, "strategy": r.strategy, "pattern": r.pattern}
    ok_all = tot_all = 0.0
    for uri, thr in SLA_MS.items():
        if uri in b:
            ok, tot = within(b[uri], thr / 1000)
            ok_all, tot_all = ok_all + ok, tot_all + tot
            name = uri.strip("/").split("/")[0]
            row[f"sla_{name}_%"] = round(100 * ok / tot, 2) if tot else np.nan
            row[f"p95_{name}_ms"] = round(1000 * p_quantile(b[uri], 0.95), 1)
    row["sla_overall_%"] = round(100 * ok_all / tot_all, 2) if tot_all else np.nan
    row["requests"] = int(tot_all)
    row["errors_5xx"] = int(float(errors[0]["value"][1])) if errors else 0
    row["scaleup_events"] = len(ups)
    row["ready_in_time_%"] = round(100 * np.mean([u == 0 for u in ups]), 1) if ups else np.nan
    row["mean_scaleout_lag_s"] = round(float(np.mean(ups)), 1) if ups else np.nan
    row["max_scaleout_lag_s"] = round(float(np.max(ups)), 1) if ups else np.nan
    row["mean_scaledown_s"] = round(float(np.mean(downs)), 1) if downs else np.nan
    row["under_pod_min"] = round(float(np.clip(need_t - rep, 0, None).sum() * STEP / 60), 1)
    row["over_pod_min"] = round(float(np.clip(rep - need_t, 0, None).sum() * STEP / 60), 1)
    row["pod_hours"] = round(float(rep.sum() * STEP / 3600), 3)
    row["est_cost_eur"] = round(row["pod_hours"] * POD_SHARE * NODE_EUR_PER_HOUR, 4)
    rows.append(row)
    timeseries[(r.pattern, r.strategy)] = (start, rep, need_t, p95)
    print(f"analysed {r.run_id}")

summary = pd.DataFrame(rows)
summary.to_csv(f"{OUT}/summary.csv", index=False)
print("\n" + summary.to_string(index=False))

for pattern in summary.pattern.unique():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    first = True
    for strategy in ["hpa", "scheduled", "predictive"]:
        if (pattern, strategy) not in timeseries:
            continue
        start, rep, need_t, p95 = timeseries[(pattern, strategy)]
        x = (rep.index - start) / SEC_PER_SIM_HOUR
        if first:
            a1.step(x, need_t.values, where="post", color="black", lw=2, ls="--", zorder=5, label="needed")
            first = False
        a1.step(x, rep.values, where="post", label=f"{strategy} (ready pods)")
        a2.plot((p95.index - start) / SEC_PER_SIM_HOUR, p95.values * 1000, label=strategy)
    a1.set_ylabel("pods")
    a1.set_title(f"{pattern}: pods needed vs ready")
    a1.legend()
    a2.set_ylabel("p95 latency /samples (ms)")
    a2.axhline(SLA_MS["/samples"], color="red", ls="--", label="SLA")
    a2.set_xlabel("simulated hour")
    a2.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/plot_{pattern}.png", dpi=120)
print(f"\nsaved {OUT}/summary.csv and {OUT}/plot_*.png")