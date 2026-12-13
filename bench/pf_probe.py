#!/usr/bin/env python3
"""pf_probe.py - cold prompt reads against a running Strata server, one per (pipe value, size), with the engine's own
numbers (prompt N tokens = R reused + K read in X ms) and, when the engine runs with STRATA_PREFILL_TIMING=1, its phase
lines.  2026-11-08 prefill window.

  pf_probe.py <url> <model> <label> --sizes 4096,16384 [--pipe default,1,1024] [--out results/pf.jsonl]
              [--log /root/strata-ab/logs/strata-engine.log] [--cool 50] [--gen 0]

Every read starts with a fresh nonce line, so nothing but the chat template's first tokens can be reused.  --pipe
'default' sends no strata_tune (the engine's own chunking); a number sends strata_tune.prefill_pipe.  --gen N > 0 also
generates N greedy tokens and stores the text (for comparing numerics between engine settings).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("label")
ap.add_argument("--sizes", default="4096")
ap.add_argument("--pipe", default="default")
ap.add_argument("--out", default="/root/strata-ab/results/pf-20261108.jsonl")
ap.add_argument("--log", default="/root/strata-ab/logs/strata-engine.log")
ap.add_argument("--cool", type=float, default=50.0)
ap.add_argument("--gen", type=int, default=0)
ap.add_argument("--fixed", action="store_true", help="no nonce: the same text every time (with --gen, for numerics)")
a = ap.parse_args()

docs = sorted(glob.glob("/root/strata-ab/src/Strata-0212/docs/*.md")) + sorted(glob.glob("/root/strata-ab/src/Strata-0212/src/prefill/*.cpp"))
corpus = "\n\n".join(open(p, encoding="utf-8", errors="replace").read() for p in docs)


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


RX = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
seq = int(time.time()) % 100000
for pipe in a.pipe.split(","):
    for size in [int(s) for s in a.sizes.split(",")]:
        seq += 1
        cool(a.cool)
        head = "Summarize the following text in one word.\n" if a.fixed else f"[read {seq}-{os.getpid()}] Summarize the following text in one word.\n"
        body = corpus[: int(size * 3.55)]
        req = {"model": a.model, "messages": [{"role": "user", "content": head + body}],
               "max_tokens": max(1, a.gen), "temperature": 0, "stream": False}
        if pipe != "default":
            req["strata_tune"] = {"prefill_pipe": float(pipe)}
        pos = os.path.getsize(a.log) if os.path.exists(a.log) else 0
        t0 = time.time()
        r = json.loads(urllib.request.urlopen(urllib.request.Request(
            a.url + "/v1/chat/completions", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}),
            timeout=1800).read())
        wall = time.time() - t0
        time.sleep(1.0)
        with open(a.log, encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            new = f.read()
        row = {"label": a.label, "pipe": pipe, "size": size, "wall_s": round(wall, 2), "peak_after_C": hottest(),
               "usage": r.get("usage")}
        m = RX.findall(new)
        if m:
            n, reused, read, ms = map(int, m[-1])
            row.update(prompt_tokens=n, reused=reused, read=read, read_ms=ms, read_tps=round(read / (ms / 1000.0), 1))
        row["timing"] = [l for l in new.splitlines() if "prefill timing" in l or "prompt chunk" in l or "pipe" in l.lower()][-6:]
        if a.gen:
            row["text"] = r["choices"][0]["message"].get("content")
            row["reasoning"] = r["choices"][0]["message"].get("reasoning_content")
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{a.label}] pipe={pipe:>7} size={size:6}: {row.get('read', '?')} read in {row.get('read_ms', '?')} ms "
              f"= {row.get('read_tps', '?')} tok/s (reused {row.get('reused', '?')}), after {row['peak_after_C']:.0f} C", flush=True)
        for l in row["timing"]:
            if "GPU timeline" in l:
                print("    " + l.split("strata prefill timing: ", 1)[-1][:900], flush=True)
