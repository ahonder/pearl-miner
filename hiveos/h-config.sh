#!/usr/bin/env bash
# HiveOS flight sheet -> ayar dosyasi
[[ -z $CUSTOM_TEMPLATE ]] && echo -e "${YELLOW}CUSTOM_TEMPLATE bos: 'cuzdan.isci' ya da %WAL%.%WORKER_NAME% yazin${NOCOLOR}" && return 1
[[ -z $CUSTOM_URL ]] && echo -e "${YELLOW}CUSTOM_URL bos: havuz adresini yazin (or. stratum+tcp://prl.kryptex.network:7048)${NOCOLOR}" && return 1
mkdir -p "$(dirname "$CUSTOM_CONFIG_FILENAME")"
{
  echo "POOL=\"$(echo "$CUSTOM_URL" | awk '{print $1}')\""
  echo "TEMPLATE=\"$CUSTOM_TEMPLATE\""
  echo "EXTRA=\"$CUSTOM_USER_CONFIG\""
} > "$CUSTOM_CONFIG_FILENAME"
