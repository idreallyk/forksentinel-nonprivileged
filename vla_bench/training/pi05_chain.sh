#!/bin/bash
# Wait for OFT 40k, then convert insert-v1 -> LeRobot, stats, train pi0.5 LoRA.
set -eu
export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf
export HF_HUB_DISABLE_XET=1
export HF_LEROBOT_HOME=/root/autodl-tmp/lerobot
export OPENPI_DATA_HOME=/root/autodl-tmp/openpi_cache
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export GIT_LFS_SKIP_SMUDGE=1

OPENPI=/root/autodl-tmp/src/openpi
OFT_LOG=/root/autodl-tmp/logs/oft_train.log
CHAIN_LOG=/root/autodl-tmp/logs/pi05_chain.log
STATUS=/root/autodl-tmp/logs/pi05_chain_status.txt
PKG=/root/autodl-tmp/forklift_insert_v1
WEIGHTS="$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params"

mkdir -p /root/autodl-tmp/logs "$HF_LEROBOT_HOME" "$OPENPI_DATA_HOME" /root/.cache \
         /root/autodl-tmp/pi05_runs "$OPENPI/assets" "$OPENPI/checkpoints"
ln -sfn "$OPENPI_DATA_HOME" /root/.cache/openpi
cd "$OPENPI"

log() {
  line="$(date '+%F %H:%M:%S') $*"
  echo "$line"
  echo "$line" >> "$CHAIN_LOG"
  echo "$line" > "$STATUS"
}

wait_oft() {
  log "waiting for OFT step 40000"
  while true; do
    if grep -q "Saved merged model for Step 40000" "$OFT_LOG"; then
      log "OFT 40000 checkpoint saved"
      break
    fi
    if grep -q "Traceback" "$OFT_LOG"; then
      if ! pgrep -f "/root/autodl-tmp/envs/oft/bin/python" >/dev/null 2>&1; then
        log "FAILED OFT crashed before 40000"
        exit 3
      fi
    fi
    sleep 60
  done
  for _ in $(seq 1 40); do
    apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)"
    if [ -z "$apps" ]; then
      log "GPU is free"
      return
    fi
    log "GPU still held, waiting"
    sleep 30
  done
  log "stopping leftover OFT python so pi0.5 can use the GPU"
  pkill -f "/root/autodl-tmp/envs/oft/bin/python" || true
  sleep 15
}

download_weights() {
  if [ -d "$WEIGHTS" ] && [ "$(find "$WEIGHTS" -type f | wc -l)" -gt 2 ]; then
    log "pi05_base already cached"
    return
  fi
  log "downloading pi05_base weights"
  uv run python - <<'PY'
import os, traceback
from pathlib import Path
os.environ.setdefault("OPENPI_DATA_HOME", "/root/autodl-tmp/openpi_cache")
url = "gs://openpi-assets/checkpoints/pi05_base/params"
try:
    from openpi.shared import download
    print(download.maybe_download(url))
except Exception as exc:
    print("maybe_download failed:", exc)
    traceback.print_exc()
    dest = Path("/root/autodl-tmp/openpi_cache/openpi-assets/checkpoints/pi05_base/params")
    dest.parent.mkdir(parents=True, exist_ok=True)
    import gcsfs
    fs = gcsfs.GCSFileSystem(token="anon")
    print("gcsfs anon ls:")
    print(fs.ls("openpi-assets/checkpoints/pi05_base"))
    fs.get("openpi-assets/checkpoints/pi05_base/params", str(dest), recursive=True)
    print("anon copy done", dest)
PY
  if [ ! -d "$WEIGHTS" ] || [ "$(find "$WEIGHTS" -type f | wc -l)" -lt 1 ]; then
    log "FAILED could not download pi05_base"
    exit 4
  fi
  log "pi05_base ready $(du -sh "$WEIGHTS" | awk '{print $1}')"
}

convert_data() {
  meta=""
  for cand in \
      "$HF_LEROBOT_HOME/local/forklift_dock/meta/info.json" \
      "$HF_LEROBOT_HOME/local/forklift_dock/meta/episodes.jsonl"; do
    if [ -f "$cand" ]; then
      meta="$cand"
    fi
  done
  if [ -n "$meta" ]; then
    log "LeRobot dataset already present ($meta)"
    return
  fi
  test -f "$PKG/manifest.json"
  log "converting train split of forklift_insert_v1"
  uv run python /root/vla_bench/remote/convert_lerobot.py \
      --package "$PKG" --splits train --repo-id local/forklift_dock
  log "LeRobot convert done"
}

compute_stats() {
  if [ -f "$OPENPI/assets/pi05_forklift_lora/local/forklift_dock/norm_stats.json" ] \
     || [ -f "$OPENPI/assets/local/forklift_dock/norm_stats.json" ]; then
    log "norm stats already present"
    return
  fi
  log "computing norm stats"
  uv run scripts/compute_norm_stats.py --config-name pi05_forklift_lora
  log "norm stats done"
}

start_train() {
  log "starting pi05_forklift_lora 20k"
  uv run scripts/train.py pi05_forklift_lora \
    --exp-name run1 \
    --overwrite \
    --no-wandb-enabled \
    --checkpoint-base-dir /root/autodl-tmp/pi05_runs \
    --assets-base-dir /root/autodl-tmp/src/openpi/assets
  log "PI05_TRAIN_DONE"
}

log "pi05 chain start"
wait_oft
download_weights
convert_data
compute_stats
start_train
