#!/usr/bin/env bash
# Fill the 35 episodes the first pass lost to the collector's consecutive-failure
# guard. Seeds continue exactly where each batch stopped, so anomaly types stay
# on the same seed%6 cycle and the set remains reproducible.
set -u
cd "$(dirname "$0")"

ISAAC="C:/isaacsim/python.bat"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

# row slot seed_start count
CONFIGS=(
  "0 2  1017 3"
  "1 6  2010 10"
  "2 9  3002 18"
  "4 11 5016 4"
)

started=$(date +%s)
for cfg in "${CONFIGS[@]}"; do
  read -r row slot seed count <<< "$cfg"
  tag="R${row}s${slot}"
  echo "=== fill $tag  seeds ${seed}..$((seed+count-1))  ($count) ===  $(date +%H:%M:%S)"
  "$ISAAC" run_anomaly_episode.py \
      --segment --vla-v2 --vla-v3 \
      --row "$row" --src-slot "$slot" \
      --num-episodes "$count" --seed "$seed" --no-video \
      > "$LOG_DIR/${tag}.fill.stdout.log" 2> "$LOG_DIR/${tag}.fill.stderr.log"
  n=$(ls -d "C:/Users/70650/Desktop/Forklift_DATACOLLECTION/episodes_anomaly_v1/ep_anomaly_v1_"* 2>/dev/null | wc -l)
  echo "    $tag done; total on disk: $n"
done
echo "=== fill finished in $(( ($(date +%s) - started) / 60 )) min ==="
