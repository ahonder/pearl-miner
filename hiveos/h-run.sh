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
    raw=$(cat /tmp/pearlminer/gpu*.json 2>/dev/null | jq -s -c 'sort_by(.gpu)' 2>/dev/null)
    if [[ -n "$raw" && "$raw" != "[]" ]]; then
      now=$(date +%s)
      jq -r --argjson now "$now" '
        def f(x; d): if x == null then "-" else (x * pow(10; d) | round / pow(10; d) | tostring) end;
        "==== OZET | toplam " + f([.[] | (if ($now - .ts) < 180 then .ths else 0 end)] | add; 1) + " TH/s | kabul " +
          ([.[].acc] | add | tostring) + " / red " + ([.[].rej] | add | tostring) + " ====",
        (.[] | "GPU\(.gpu)  \((.name // "?") | sub("NVIDIA GeForce "; "") | .[0:12])  " +
          (if ($now - .ts) < 180 then f(.ths; 1) + " TH/s" else "DURDU" end) +
          "  \(f(.temp; 0))C  fan \(f(.fan; 0))%  \(f(.power; 0))W  kabul \(.acc)/red \(.rej)")' <<< "$raw"
    fi
    sleep 60
  done
}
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
done 2>&1 | tee -a "$LOG" &
summary 2>&1 | tee -a "$LOG"
