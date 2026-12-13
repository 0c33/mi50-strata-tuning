#!/usr/bin/env python3
"""dec_ctx.py - 2026-11-11: decode speed at long context, where the user's agent sessions spend 86 % of the engine's time
(11-10: 339 requests, 1560 s reading prompts, 9858 s decoding; 27 tok/s at 60k+ context, 32 below 20k).

Builds ONE conversation of --ctx tokens (a code base), then plays agent turns: each turn appends a short request for code
about the text and generates up to --gen tokens (thinking off, greedy), so the context stays near --ctx.  Per-request
settings alternate turn by turn (strata_tune: spec_min_p / pcie_frac; 'default' = the server's), so they see the same
context and the same kind of text.  With the engine started with STRATA_DECODE_TIMING=1 every row carries its window
breakdown.

  dec_ctx.py <url> <model> <label> [--ctx 100000] [--turns 6] [--gen 400]
             [--arms default,spec_min_p=0.3,spec_min_p=0.7] [--out results/dec-20261111.jsonl]
"""
import argparse
import glob
import json
import os
import re
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("label")
ap.add_argument("--ctx", type=int, default=100000)
ap.add_argument("--turns", type=int, default=6)
ap.add_argument("--gen", type=int, default=400)
ap.add_argument("--arms", default="default")
ap.add_argument("--out", default="/root/strata-ab/results/dec-20261111.jsonl")
ap.add_argument("--log", default="/root/strata-ab/logs/strata-engine.log")
ap.add_argument("--cool", type=float, default=55.0)
a = ap.parse_args()

files = sorted(glob.glob("/root/strata-ab/src/Strata-0212/docs/*.md")) + \
    sorted(glob.glob("/root/strata-ab/src/Strata-0212/src/**/*.cpp", recursive=True))
corpus = "\n\n".join(open(p, encoding="utf-8", errors="replace").read() for p in files)
RX = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms "
                r"\(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
TASKS = ["Write a C++ function that parses one line of the configuration format described above and returns a struct. "
         "Code only, no explanation.",
         "Write a Python script that reads the log lines this code prints and plots the read speed per chunk. Code only.",
         "Write a unit test (C++, no framework) for the expert layout functions in the text above. Code only.",
         "Rewrite the prefill chunk planner from the text above as a short Python function with type hints. Code only.",
         "Write a bash script that starts the server with the settings named above and waits until it answers. Code only.",
         "Write a C++ class that keeps the per-layer timing marks described above and prints a table. Code only."]


def hottest():
    v = []
    for p in glob.glob("/sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input"):
        try:
            v.append(int(open(p).read()) / 1000.0)
        except OSError:
            pass
    return max(v) if v else 0.0


def cool(limit):
    t0 = time.time()
    while hottest() >= limit and time.time() - t0 < 600:
        time.sleep(3)


def ask(messages, arm, max_tokens):
    req = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False,
           "chat_template_kwargs": {"enable_thinking": False}}
    if arm != "default":
        k, v = arm.split("=")
        req["strata_tune"] = {k: float(v)}
    pos = os.path.getsize(a.log) if os.path.exists(a.log) else 0
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(
        a.url + "/v1/chat/completions", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}),
        timeout=3600).read())
    wall = time.time() - t0
    time.sleep(1.0)
    with open(a.log, encoding="utf-8", errors="replace") as f:
        f.seek(pos)
        new = f.read()
    row = {"wall_s": round(wall, 2), "usage": r.get("usage")}
    m = RX.findall(new)
    if m:
        n, reused, read, rms, rtps, gen, gms, gtps, acc, drafts = m[-1]
        row.update(prompt_tokens=int(n), reused=int(reused), read=int(read), read_ms=int(rms), gen=int(gen), gen_ms=int(gms),
                   gen_tps=float(gtps), drafts_accepted=int(acc), drafts=int(drafts))
    row["timing"] = [l for l in new.splitlines() if "decode timing" in l or "decode GPU stages" in l
                     or "hit rate" in l or "KV streaming" in l][-8:]
    return r["choices"][0]["message"].get("content") or "", row


def log(row):
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


nonce = f"{int(time.time()) % 100000}-{os.getpid()}"
msgs = [{"role": "user", "content": f"[session {nonce}] Here is a code base and its documentation. Read it, then reply with "
                                    f"exactly OK.\n\n{corpus[: int(a.ctx * 3.55)]}"}]
cool(a.cool)
reply, row = ask(msgs, "default", 4)
row.update(label=a.label, kind="build", arm="default")
log(row)
print(f"[{a.label}] build: prompt {row.get('prompt_tokens', '?')} read in {row.get('read_ms', '?')} ms; reply {reply!r}", flush=True)
msgs.append({"role": "assistant", "content": reply})
arms = a.arms.split(",")
for turn in range(a.turns):
    for i in range(len(arms)):
        arm = arms[(i + turn) % len(arms)]                   # the order rotates turn by turn
        task = TASKS[(turn * len(arms) + i) % len(TASKS)]
        msgs.append({"role": "user", "content": task})
        cool(a.cool)
        reply, row = ask(msgs, arm, a.gen)
        msgs.append({"role": "assistant", "content": reply})
        row.update(label=a.label, kind="turn", arm=arm, turn=turn)
        log(row)
        print(f"[{a.label}] turn {turn} {arm:>16}: {row.get('gen', '?')} tokens at {row.get('gen_tps', '?')} tok/s "
              f"(drafts {row.get('drafts_accepted', '?')}/{row.get('drafts', '?')}), prompt {row.get('prompt_tokens', '?')} "
              f"({row.get('read', '?')} read in {row.get('read_ms', '?')} ms)", flush=True)
        for l in row["timing"]:
            if "decode timing" in l or "GPU stages" in l:
                print("    " + l.split("strata ", 1)[-1][:600], flush=True)
