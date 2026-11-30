#!/usr/bin/env bash
# HiveOS istatistikleri: khs (toplam kH/s) ve stats (JSON)
khs=0
stats="null"
raw=$(cat /tmp/pearlminer/gpu*.json 2>/dev/null | jq -s -c 'sort_by(.gpu)' 2>/dev/null)
if [[ -n "$raw" && "$raw" != "[]" ]]; then
  now=$(date +%s)
  # 3 dakikadan eski veri = o kart durmus kabul edilir (hiz 0)
  khs=$(jq --argjson now "$now" '[.[] | (if ($now - .ts) < 180 then .ths else 0 end) * 1000000000] | add | floor' <<< "$raw")
  stats=$(jq -c --argjson now "$now" --arg ver "$CUSTOM_VERSION" '{
      hs: [.[] | (if ($now - .ts) < 180 then .ths else 0 end) * 1000000000 | floor],
      hs_units: "khs",
      temp: [.[] | (.temp // 0)],
      fan: [.[] | (.fan // 0)],
      uptime: ([.[].uptime] | max),
      ar: [([.[].acc] | add), ([.[].rej] | add)],
      bus_numbers: [.[] | (.bus // null)],
      algo: "pearl",
      ver: $ver
    }' <<< "$raw")
fi
[[ -z $khs ]] && khs=0
[[ -z $stats ]] && stats="null"
