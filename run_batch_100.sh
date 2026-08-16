#!/usr/bin/env bash
# 100 anomaly episodes across 5 rack/slot configurations.
# Anomaly type is seed % 6, so a contiguous seed block covers all six evenly.
set -u
cd "$(dirname "$0")"

ISAAC="C:/isaacsim/python.bat"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

# row  slot  seed_base   (20 episodes each -> 100 total)
CONFIGS=(
  "0 2 1000"
  "1 6 2000"
  "2 9 3000"
  "3 4 4000"
  "4 11 5000"
)

started=$(date +%s)
for cfg in "${CONFIGS[@]}"; do
  read -r row slot seed <<< "$cfg"
  tag="R${row}s${slot}"
  echo "=== batch $tag  seeds ${seed}..$((seed+19)) ===  $(date +%H:%M:%S)"
  "$ISAAC" run_anomaly_episode.py \
      --segment --vla-v2 --vla-v3 \
      --row "$row" --src-slot "$slot" \
      --num-episodes 20 --seed "$seed" --no-video \
      > "$LOG_DIR/${tag}.stdout.log" 2> "$LOG_DIR/${tag}.stderr.log"
  done_n=$(ls -d "C:/Users/70650/Desktop/Forklift_DATACOLLECTION/episodes_anomaly_v1/ep_anomaly_v1_"* 2>/dev/null | wc -l)
  echo "    batch $tag finished; episodes on disk: $done_n"
done
echo "=== all batches done in $(( ($(date +%s) - started) / 60 )) min ==="
