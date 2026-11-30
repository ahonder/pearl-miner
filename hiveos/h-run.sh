#!/usr/bin/env bash
# Her GPU icin ayri madenci sureci; cokerse 10 sn sonra yeniden baslar.
cd "$(dirname "$0")"
. h-manifest.conf
. "$CUSTOM_CONFIG_FILENAME" || { echo "ayar dosyasi yok"; exit 1; }
mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
LOG="$CUSTOM_LOG_BASENAME.log"
PY=./python/bin/python3
[[ -x "$PY" ]] || { echo "paket eksik: $PY yok" | tee -a "$LOG"; sleep 30; exit 1; }
export PYTHONPATH="$(pwd)/lib:$(pwd)/miner"
export PYTHONDONTWRITEBYTECODE=1
WALLET="${TEMPLATE%%.*}"; WORKER="${TEMPLATE#*.}"
[[ "$WORKER" == "$TEMPLATE" || -z "$WORKER" ]] && WORKER="${WORKER_NAME:-hiveos}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONIOENCODING=utf-8
mkdir -p /tmp/pearlminer && rm -f /tmp/pearlminer/gpu*.json
GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
[[ -z "$GPUS" ]] && { echo "NVIDIA GPU bulunamadi"; sleep 30; exit 1; }
echo "Havuz: $POOL | cuzdan: $WALLET | isci: $WORKER | GPU'lar: $(echo $GPUS | tr '\n' ' ')" | tee -a "$LOG"
trap 'kill 0' EXIT INT TERM
for g in $GPUS; do
  (
    while true; do
      "$PY" -u miner/pearl_miner.py --pool "$POOL" --wallet "$WALLET" --worker "$WORKER" --gpu "$g" \
        --stats-file "/tmp/pearlminer/gpu$g.json" $EXTRA 2>&1 | sed -u "s/^/[GPU$g] /"
      echo "[GPU$g] madenci durdu, 10 sn sonra yeniden baslatiliyor"
      sleep 10
    done
  ) &
  sleep 2
done 2>&1 | tee -a "$LOG"
