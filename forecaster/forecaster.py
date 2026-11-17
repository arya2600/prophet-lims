"""Serves Prophet's pre-computed forecast to KEDA: 'how many pods are needed now?'"""
import csv
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PATTERN = os.environ.get("PATTERN", "steady")
START = int(os.environ.get("START_EPOCH", "0"))                  # replay start time
LEAD_S = int(os.environ.get("LEAD_SECONDS", "60"))               # look 1 real minute ahead
SEC_PER_HOUR = int(os.environ.get("SECONDS_PER_SIM_HOUR", "300"))  # 1 simulated hour = 5 min

with open(f"/forecasts/forecast_{PATTERN}.csv") as f:
    PODS = {int(r["sim_hour"]): int(r["pods"]) for r in csv.DictReader(f)}

def current():
    t = time.time() - START + LEAD_S
    if START == 0 or t < 0:
        return None, 1
    h = int(t // SEC_PER_HOUR)
    return h, PODS.get(h, 1)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        h, pods = current()
        if self.path.startswith("/pods"):
            body = json.dumps({"pods": pods, "sim_hour": h, "pattern": PATTERN}).encode()
            ctype = "application/json"
        elif self.path.startswith("/metrics"):
            body = f"lims_forecast_desired_pods {pods}\n".encode()
            ctype = "text/plain"
        else:
            body, ctype = b"ok", "text/plain"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

HTTPServer(("", 8080), Handler).serve_forever()