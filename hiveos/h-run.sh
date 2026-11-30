#!/usr/bin/env bash
# Her GPU icin ayri madenci sureci; cokerse 10 sn sonra yeniden baslar.
cd "$(dirname "$0")"
. h-manifest.conf
# Ayar: once HiveOS'un urettigi dosya; yoksa dogrudan wallet.conf'tan (HiveOS h-run oncesi h-config'i her zaman calistirmiyor)
if [[ -f "$CUSTOM_CONFIG_FILENAME" ]]; then
  . "$CUSTOM_CONFIG_FILENAME"
fi
if [[ -z "$POOL" || -z "$TEMPLATE" ]]; then
  [[ -f /hive-config/wallet.conf ]] && . /hive-config/wallet.conf
  POOL="$(echo "$CUSTOM_URL" | awk '{print $1}')"
  TEMPLATE="$CUSTOM_TEMPLATE"
  EXTRA="$CUSTOM_USER_CONFIG"
fi
[[ -z "$POOL" ]] && { echo "Havuz adresi yok: flight sheet'te Pool URL girin"; sleep 30; exit 1; }
[[ -z "$TEMPLATE" ]] && { echo "Cuzdan yok: flight sheet'te Wallet and worker template girin"; sleep 30; exit 1; }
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
# Dakikada bir tum kartlarin ozet tablosu
summary() {
  sleep 75
  while true; do
    "$PY" miner/summary.py /tmp/pearlminer
    sleep 60
  done
}
for g in $GPUS; do
  (
    while true; do
      "$PY" -u miner/pearl_miner.py --quiet --pool "$POOL" --wallet "$WALLET" --worker "$WORKER" --gpu "$g" \
        --stats-file "/tmp/pearlminer/gpu$g.json" $EXTRA 2>&1 | sed -u "s/^/[GPU$g] /"
      rc=${PIPESTATUS[0]}
      if [[ $rc -eq 3 ]]; then
        echo "[GPU$g] kart kullanilamiyor, 5 dk sonra tekrar denenecek"
        sleep 300
      else
        echo "[GPU$g] madenci durdu, 10 sn sonra yeniden baslatiliyor"
        sleep 10
      fi
    done
  ) &
  sleep 2
done 2>&1 | tee -a "$LOG" &
summary 2>&1 | tee -a "$LOG"
