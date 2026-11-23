#!/bin/bash
# Runs every (strategy, pattern) combination one after another and logs the run times.
# Usage:  ./run_experiment.sh
# Options (environment variables):
#   STRATEGIES="hpa scheduled predictive"   PATTERNS="steady burst overnight"
#   MAX_MINUTES=120 (one simulated day)     SETTLE_SECONDS=120 (rest at 1 pod before each run)
set -u
cd "$(dirname "$0")"
source azure.env
STRATEGIES=${STRATEGIES:-"hpa scheduled predictive"}
PATTERNS=${PATTERNS:-"steady burst overnight"}
MAX_MINUTES=${MAX_MINUTES:-120}
SETTLE_SECONDS=${SETTLE_SECONDS:-120}

mkdir -p results/runs
[ -f results/runs.csv ] || echo "run_id,strategy,pattern,minutes,planned_start,replay_start,replay_end,status" > results/runs.csv

log() { echo "$(date +%H:%M:%S)  $*"; }

reset_cluster() {
  log "Reset: removing autoscalers and replay jobs, back to 1 pod"
  kubectl delete scaledobject --all -n lims --ignore-not-found >/dev/null
  kubectl delete hpa lims-api-hpa -n lims --ignore-not-found >/dev/null
  kubectl delete job --all -n lims --ignore-not-found >/dev/null
  kubectl scale deployment lims-api -n lims --replicas=1 >/dev/null
  for i in $(seq 1 60); do
    n=$(kubectl get pods -n lims -l app=lims-api --no-headers 2>/dev/null | wc -l | tr -d ' ')
    r=$(kubectl get deploy lims-api -n lims -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
    [ "$n" = "1" ] && [ "$r" = "1" ] && break
    sleep 10
  done
  log "Settling for ${SETTLE_SECONDS}s at 1 pod"
  sleep "$SETTLE_SECONDS"
}

apply_strategy() {   # strategy pattern start_epoch
  case $1 in
    hpa)
      kubectl apply -f k8s/scalers/hpa.yaml ;;
    scheduled)
      python make_scheduled_keda.py "$(date -r "$3" +%H:%M)" > /dev/null
      kubectl apply -f k8s/scalers/keda-scheduled.yaml ;;
    predictive)
      kubectl set env deployment/forecaster -n lims PATTERN="$2" START_EPOCH="$3" >/dev/null
      kubectl rollout status deployment/forecaster -n lims --timeout=180s >/dev/null
      kubectl apply -f k8s/scalers/keda-predictive.yaml ;;
  esac
}

wait_job() {   # job deadline_epoch  -> 0 ok, 1 failed, 2 timed out
  while [ "$(date +%s)" -lt "$2" ]; do
    s=$(kubectl get job "$1" -n lims -o jsonpath='{.status.succeeded}' 2>/dev/null)
    f=$(kubectl get job "$1" -n lims -o jsonpath='{.status.failed}' 2>/dev/null)
    [ "$s" = "1" ] && return 0
    [ "$f" = "1" ] && return 1
    sleep 30
  done
  return 2
}

for P in $PATTERNS; do
  for S in $STRATEGIES; do
    RUN="${S}_${P}"
    log "===== RUN $RUN ($MAX_MINUTES min) ====="
    reset_cluster
    START=$(( ( $(date +%s) / 60 + 3 ) * 60 ))          # a full minute, 2-3 min from now
    apply_strategy "$S" "$P" "$START"
    log "Replay starts at $(date -r "$START" +%H:%M:%S)"
    sleep $(( START - $(date +%s) ))
    ./start_replay.sh "$P" "$MAX_MINUTES" >/dev/null
    if wait_job "replay-$P" $(( START + MAX_MINUTES * 60 + 900 )); then STATUS=ok; else STATUS=failed; fi
    kubectl logs -n lims "job/replay-$P" > "results/runs/$RUN.log" 2>/dev/null
    RS=$(grep -o 'REPLAY_START_EPOCH=[0-9]*' "results/runs/$RUN.log" | cut -d= -f2)
    RE=$(grep -o 'REPLAY_END_EPOCH=[0-9]*' "results/runs/$RUN.log" | cut -d= -f2)
    NS=$(grep -c "NO SUMMARY" "results/runs/$RUN.log")
    echo "$RUN,$S,$P,$MAX_MINUTES,$START,${RS:-},${RE:-},$STATUS" >> results/runs.csv
    log "Finished $RUN: status=$STATUS, NO SUMMARY lines=$NS"
  done
done

reset_cluster
log "All runs complete. See results/runs.csv"