#!/bin/bash
# Usage: ./start_replay.sh <steady|burst|overnight> [max_minutes]
set -e
source azure.env
P=$1; MAX=${2:-100000}
kubectl delete job "replay-$P" -n lims --ignore-not-found
kubectl create configmap "replay-$P" -n lims --from-file=plan.csv="results/replay_$P.csv" \
  --dry-run=client -o yaml | kubectl apply -f -
sed -e "s/PATTERN/$P/g" -e "s|IMAGE|$ACR.azurecr.io/replayer:0.4|" -e "s/MAXMIN/$MAX/" \
  k8s/replay-job.yaml | kubectl apply -f -
echo "Started replay-$P. Follow with: kubectl logs -n lims -f job/replay-$P"
