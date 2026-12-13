#!/bin/bash
# switch_vision.sh - 2026-11-11: production restart onto the vision config (user: "run vision ... computer use")
set -u
L=/root/strata-ab/logs/pf-1111/switch-vision.log
exec > >(tee -a $L) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
say "stopping production ($(grep -E '^(IMAGE|CFG)=' /etc/default/strata-flashnext | tr '\n' ' '))"
systemctl stop strata-flashnext
say "settle: $(/root/strata-ab/bench/settle.sh)"
systemctl start strata-flashnext
for i in $(seq 1 120); do curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
say "health: $(curl -s -m 5 http://127.0.0.1:8000/health)"
say "SWITCH_DONE"
