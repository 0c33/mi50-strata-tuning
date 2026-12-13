#!/bin/bash
# Sequential, resumable, SHA-256-checked Hugging Face downloads for one lane.
# Usage: dl-queue.sh <lane-name> <list-file>; list lines: <repo> <rev> <path-in-repo> <dest-dir> <bytes> <sha256>
# Each file goes through dl-curl.sh (throttled scope, curl -C - retry loop); a size or hash mismatch is logged and the
# file is renamed to <name>.bad (never used).  A file already present with the right size + hash is skipped.
set -u
LANE=$1 LIST=$2
LOG=/root/strata-ab/logs/dl-$LANE.log
while read -r REPO REV FILE DIR BYTES SHA; do
  [ -z "${REPO:-}" ] && continue
  case "$REPO" in \#*) continue ;; esac
  base=$(basename "$FILE"); sub=$(dirname "$FILE")
  dest="$DIR/$base"
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" = "$BYTES" ] && [ -f "$dest.sha256ok" ]; then
    echo "$(date +%T) skip $base (verified before)" >> "$LOG"; continue
  fi
  echo "$(date +%T) start $base ($BYTES bytes)" >> "$LOG"
  t0=$(date +%s)
  tmpd="$DIR/.dl"; mkdir -p "$tmpd/$sub"
  if [ ! -f "$dest" ]; then
    /root/strata-ab/dl-curl.sh "$REPO" "$REV" "$FILE" "$tmpd" >> "$LOG" 2>&1 || { echo "$(date +%T) FAILED $base" >> "$LOG"; continue; }
    mv "$tmpd/$FILE" "$dest"
  fi
  t1=$(date +%s)
  sz=$(stat -c %s "$dest")
  h=$(systemd-run --scope -q -p MemoryHigh=512M -p MemoryMax=1G nice -n 19 ionice -c3 sha256sum "$dest" | cut -d' ' -f1)
  if [ "$sz" = "$BYTES" ] && [ "$h" = "$SHA" ]; then
    touch "$dest.sha256ok"
    echo "$(date +%T) OK $base $sz bytes in $((t1-t0)) s ($(( sz / (t1-t0+1) / 1000000 )) MB/s), sha256 ok" >> "$LOG"
  else
    mv "$dest" "$dest.bad"
    echo "$(date +%T) MISMATCH $base size=$sz want=$BYTES sha=$h want=$SHA -> renamed .bad" >> "$LOG"
  fi
done < "$LIST"
echo "$(date +%T) lane $LANE finished" >> "$LOG"
