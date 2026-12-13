#!/bin/bash
# Resumable plain-HTTP download of one Hugging Face file (huggingface_hub refuses files > 50 GB without hf_xet, and
# hf_xet buffers GBs of RAM): curl -C - in a retry loop on the /resolve/<rev>/ URL (a fresh signed CDN URL each try),
# inside a throttled systemd scope (nice 19, idle I/O, small page-cache budget).  Usage: dl-curl.sh <repo> <rev> <file> <dir>
set -u
REPO=$1 REV=$2 FILE=$3 DIR=$4
mkdir -p "$DIR"
U="https://huggingface.co/$REPO/resolve/$REV/$FILE"
for try in $(seq 1 200); do
  systemd-run --scope -q -p CPUQuota=100% -p MemoryHigh=1G -p MemoryMax=2G \
    nice -n 19 ionice -c3 curl -sS -L --fail -C - --retry 3 --connect-timeout 30 -o "$DIR/$FILE.part" "$U" && {
      mv "$DIR/$FILE.part" "$DIR/$FILE"; echo "$(date +%T) $FILE done after $try tries"; exit 0; }
  echo "$(date +%T) $FILE try $try failed, resuming"; sleep 15
done
exit 1
