#!/bin/sh
# Replays a per-minute plan (made by make_replay.py) against the LIMS API.
PLAN=${PLAN:-/plan/plan.csv}
TARGET=${TARGET:-http://lims-api.lims.svc.cluster.local}
MAX_MINUTES=${MAX_MINUTES:-100000}

SMALL='{"testCount":2}'
MEDIUM='{"testCount":10}'
LARGE='{"testCount":21}'
BATCH='{"samples":[{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9},{"testCount":9}]}'

stream() {   # minute name qps connections url payload
  min=$1; name=$2; qps=$3; c=$4; url=$5; payload=$6
  awk -v q="$qps" 'BEGIN{exit !(q>0)}' || return 0
  if [ -n "$payload" ]; then
    out=$(fortio load -qps "$qps" -t 58s -c "$c" -p "50,95,99" \
          -content-type application/json -payload "$payload" "$url" 2>&1)
  else
    out=$(fortio load -qps "$qps" -t 58s -c "$c" -p "50,95,99" "$url" 2>&1)
  fi
  echo "min=$min stream=$name target_qps=$qps | $(echo "$out" | grep -E '^Code|All done' | tr '\n' ' ')"
}

START=$(date +%s)
echo "REPLAY_START_EPOCH=$START PLAN=$PLAN"
tail -n +2 "$PLAN" | while IFS=, read -r minute sim_hour routine batch_h q_small q_medium q_large q_results q_batches rest; do
  [ "$minute" -ge "$MAX_MINUTES" ] && break
  due=$((START + minute * 60)); now=$(date +%s)
  [ "$due" -gt "$now" ] && sleep $((due - now))
  echo "=== minute $minute (simulated hour $sim_hour)"
  stream "$minute" small   "$q_small"   16 "$TARGET/samples" "$SMALL" &
  stream "$minute" medium  "$q_medium"  16 "$TARGET/samples" "$MEDIUM" &
  stream "$minute" large   "$q_large"   16 "$TARGET/samples" "$LARGE" &
  stream "$minute" results "$q_results"  8 "$TARGET/results/r1?tests=9" "" &
  stream "$minute" batches "$q_batches" 16 "$TARGET/batches" "$BATCH" &
  wait
done
echo "REPLAY_END_EPOCH=$(date +%s)"
