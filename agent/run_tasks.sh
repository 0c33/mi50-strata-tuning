#!/bin/bash
# Agent tasks, scored pass/fail: opencode (headless, auto-approved tools) solves each task repo in a fresh copy,
# then the ORIGINAL tests (or the expected output) decide - edits to the tests do not count.
#   run_tasks.sh <base url, e.g. http://127.0.0.1:8080> <model name> <tag> [task ...]   (default: all of tasks/)
# Results: /root/strata-ab/results/agent-<tag>.jsonl (+ each run's workspace and opencode JSON events under runs/<tag>/).
# The engine must already be running (under the watchdog). TIMEOUT per task (s), default 1200.
set -u
URL=$1 MODEL=$2 TAG=$3; shift 3
A=/root/strata-ab/agent
TASKS=("$@"); [ ${#TASKS[@]} -gt 0 ] || TASKS=($(ls $A/tasks))
TIMEOUT=${TIMEOUT:-1200}
IMG=${AGENT_IMAGE:-opencode-agent:latest}
OUT=/root/strata-ab/results/agent-$TAG.jsonl
mkdir -p $A/runs/$TAG /root/strata-ab/results $A/runs/$TAG/.config/opencode
cat > $A/runs/$TAG/.config/opencode/opencode.json <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "local engine",
      "options": {"baseURL": "$URL/v1", "apiKey": "none"},
      "models": {"$MODEL": {"name": "$MODEL", "limit": {"context": 200000, "output": 16384}}}
    }
  },
  "model": "local/$MODEL",
  "autoupdate": false,
  "share": "disabled"
}
JSON
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
for t in "${TASKS[@]}"; do
  # start every task on cool cards (a long first read at the 75 W cap can otherwise reach the 80 C watchdog)
  while [ "$(hottest)" -ge "${TASK_COOL_C:-45}000" ]; do sleep 5; done
  src=$A/tasks/$t; ws=$A/runs/$TAG/$t
  rm -rf "$ws"; mkdir -p "$ws"
  (cd "$src" && tar --exclude=.expected -cf - .) | (cd "$ws" && tar -xf -)
  echo "== $TAG $t: $(head -c 120 $src/TASK.txt)..."
  t0=$(date +%s)
  docker run --rm --network host -v "$ws":/work -v $A/runs/$TAG/.config:/root/.config -w /work "$IMG" \
    timeout "$TIMEOUT" opencode run --model "local/$MODEL" --auto --format json "$(cat $src/TASK.txt)" \
    > "$ws.events.jsonl" 2> "$ws.stderr.log"
  rc=$? secs=$(( $(date +%s) - t0 ))
  # score on the original tests / expected output, in the same image (the agent's edits to tests are overwritten)
  for f in $(cd "$src" && ls test_*.py 2>/dev/null); do cp "$src/$f" "$ws/$f"; done
  if [ -f "$src/.expected" ]; then
    got=$(docker run --rm -v "$ws":/work -w /work "$IMG" timeout 60 python3 report.py access.log 2>&1)
    [ "$got" = "$(cat $src/.expected)" ] && pass=1 || pass=0
    detail=$(echo "$got" | head -5 | tr '\n' '|')
  else
    detail=$(docker run --rm -v "$ws":/work -w /work "$IMG" timeout 300 python3 -m pytest -q -p no:cacheprovider 2>&1 | tail -1)
    echo "$detail" | grep -qE '^[0-9]+ passed' && ! echo "$detail" | grep -qE 'failed|error' && pass=1 || pass=0
  fi
  echo "   -> pass=$pass rc=$rc ${secs}s: $detail"
  printf '{"tag": "%s", "task": "%s", "pass": %s, "agent_rc": %s, "seconds": %s, "detail": %s}\n' "$TAG" "$t" $pass $rc $secs \
    "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$detail")" >> "$OUT"
done
