#!/usr/bin/env python3
"""park_probe.py - 2026-11-15: a parked conversation goes to disk (STRATA_PARK_DIR, image k14park) and comes back.

R1 reads a fixed prompt (prompts/pN.json, cut to CHARS characters) with a passphrase hidden at DEPTH and asks for "OK";
R2 is a short side request (a few hundred tokens: below --conversation-cache-min-tokens it is not parked itself, but
it makes the server park R1's conversation); R3 continues R1's conversation and asks for the passphrase - the server
has to restore the parked conversation (from its files) to answer without reading the prompt again.  PASS when R3
names the passphrase AND the engine log shows the park, its write-back to the files, and the restore (no prompt read
in R3 beyond the new turn).  The cards are watched as in needle.py (ABORT_C).  Usage:
  park_probe.py <url> <model> [engine log]    env CHARS (default 60000 = ~15k tokens), DEPTH (0.4), ABORT_C (78)
"""
import glob
import json
import os
import re
import sys
import time
import urllib.request

url, model = sys.argv[1].rstrip("/"), sys.argv[2]
log_path = sys.argv[3] if len(sys.argv) > 3 else "/root/strata-ab/logs/strata-engine.log"
CHARS = int(os.environ.get("CHARS", "60000"))
DEPTH = float(os.environ.get("DEPTH", "0.4"))
ABORT_C = float(os.environ.get("ABORT_C", "78"))
here = os.path.dirname(os.path.abspath(__file__))
text = json.load(open(os.path.join(here, "prompts", "p32768.json")))["text"]
body_end = text.rfind("\n\n---\nTask:")
code = text[:body_end][:CHARS]
cut = code.find("\n", int(len(code) * DEPTH)) + 1
needle = "# NOTE: the deployment passphrase for the staging cluster is TANGERINE-4721-VELVET.\n"
doc = code[:cut] + needle + code[cut:]
SENSORS = glob.glob("/sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input")


def hottest():
    return max(int(open(s).read()) / 1000 for s in SENSORS)


def chat(messages, max_tokens):
    while hottest() >= 55:   # start every read cool
        time.sleep(2)
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    dt = time.time() - t0
    msg = r["choices"][0]["message"]["content"] or ""
    u = r.get("usage", {})
    print(f"  {dt:6.1f} s  prompt {u.get('prompt_tokens')} tokens, answer {msg.strip()[:80]!r}  (hottest {hottest():.0f} C)",
          flush=True)
    return msg, dt, u


def log_size():
    try:
        return os.path.getsize(log_path)
    except OSError:
        return 0


def log_since(pos):
    with open(log_path, "rb") as f:
        f.seek(pos)
        return f.read().decode("utf-8", "replace")


if hottest() >= ABORT_C:
    sys.exit(f"cards too hot ({hottest():.0f} C)")
q1 = doc + "\n\n---\nRead the code above. Reply with OK only."
print("R1: read the document (cold), answer OK")
pos = log_size()
a1, t1, u1 = chat([{"role": "user", "content": q1}], 8)
print("R2: a short side request (makes the server park R1's conversation)")
a2, t2, u2 = chat([{"role": "user", "content": "Give a five-word title for a chat about tea."}], 16)
log_park = log_since(pos)
pos2 = log_size()
print("R3: continue R1's conversation and ask for the passphrase (needs the parked conversation back)")
a3, t3, u3 = chat([{"role": "user", "content": q1}, {"role": "assistant", "content": a1},
                   {"role": "user", "content": "Somewhere in the code there is a comment with the deployment "
                                               "passphrase for the staging cluster. What is it? Answer with the "
                                               "passphrase only."}], 24)
time.sleep(1)
log_restore = log_since(pos2)
lines = [l for l in (log_park + log_restore).splitlines()
         if "conversation cache" in l or "SNAPSHOT_VERIFY" in l or "ERR" in l or "park" in l.lower()]
print("engine log:")
for l in lines[-14:]:
    print("   ", l[:200])
parked = re.search(r"conversation cache: parked (\d+) tokens", log_park)
in_files = re.search(r"(\d+) MiB of K/V in files, written back in ([\d.]+) ms", log_park)
restored = re.search(r"conversation cache: restored (\d+) tokens \((\w+)\) in ([\d.]+) ms", log_restore)
ok_answer = "TANGERINE-4721-VELVET" in a3.upper().replace(" ", "")
checks = {
    "R1's conversation parked": bool(parked) and int(parked.group(1)) > 1000,
    "its K/V written to the files": bool(in_files) and int(in_files.group(1)) > 0,
    "restored for R3": bool(restored) and int(restored.group(1)) > 1000,
    "R3 answered from the restored conversation": ok_answer,
    "no ERR in the engine log": "ERR" not in log_restore and "ERR" not in log_park,
    "R3 did not re-read the document": t3 < max(10.0, 0.25 * t1),
}
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
if in_files:
    print(f"  park: {in_files.group(1)} MiB in files, written back in {float(in_files.group(2)) / 1000:.2f} s")
if restored:
    print(f"  restore: {restored.group(1)} tokens ({restored.group(2)}) in {float(restored.group(3)) / 1000:.2f} s; "
          f"R1 read {u1.get('prompt_tokens')} tokens in {t1:.1f} s, R3 took {t3:.1f} s")
ok = all(checks.values())
print("PARK PROBE:", "ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
