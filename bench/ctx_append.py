#!/usr/bin/env python3
"""ctx_append.py - 2026-11-11: what an agent turn costs at long context, and which prompt chunking serves it best.

Production traffic (11-10): appends of 500-1400 tokens to a 160-170k conversation read at 117-165 tok/s, ~4 s per prompt
chunk, and --prefill-pipe 512 cut a 1417-token append into 2 x 768.  This builds ONE long conversation (--ctx tokens, a
cold read), then grows it like an agent does: each turn = the previous turn's reply + a new user message of N tokens, so
the engine reuses everything before it (the probe checks that it did).  Each turn's prompt chunking comes from the request
key strata_tune.prefill_pipe: 'default' (the server's --prefill-pipe), '0' (off: chunks of up to the buffers' size), or a
b/a value.  The sizes x pipes are visited in rounds, the pipes alternating inside each size, so the context grows evenly
under every arm.

  ctx_append.py <url> <model> <label> [--ctx 150000] [--sizes 512,1500,4700] [--pipes default,0,2048] [--rounds 2]
                [--out results/ctx-20261111.jsonl] [--log /root/strata-ab/logs/strata-engine.log]
Thinking off, greedy, replies of at most --gen (8) tokens.  Every row: the engine's own numbers and, when the engine runs
with STRATA_PREFILL_TIMING=1, its phase lines.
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
ap.add_argument("--ctx", type=int, default=150000)
ap.add_argument("--sizes", default="512,1500,4700")
ap.add_argument("--pipes", default="default,0,2048")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--gen", type=int, default=8)
ap.add_argument("--out", default="/root/strata-ab/results/ctx-20261111.jsonl")
ap.add_argument("--log", default="/root/strata-ab/logs/strata-engine.log")
ap.add_argument("--cool", type=float, default=55.0)
a = ap.parse_args()

files = sorted(glob.glob("/root/strata-ab/src/Strata-0212/docs/*.md")) + \
    sorted(glob.glob("/root/strata-ab/src/Strata-0212/src/**/*.cpp", recursive=True))
corpus = "\n\n".join(open(p, encoding="utf-8", errors="replace").read() for p in files)
RX = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")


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


def ask(messages, pipe):
    req = {"model": a.model, "messages": messages, "max_tokens": a.gen, "temperature": 0, "stream": False,
           "chat_template_kwargs": {"enable_thinking": False}}
    if pipe != "default":
        req["strata_tune"] = {"prefill_pipe": float(pipe)}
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
        n, reused, read, ms = map(int, m[-1])
        row.update(prompt_tokens=n, reused=reused, read=read, read_ms=ms, read_tps=round(read / (ms / 1000.0), 1))
    row["plan"] = [l for l in new.splitlines() if "tokens in" in l and "chunks over" in l][-2:]
    row["timing"] = [l for l in new.splitlines() if "prefill timing" in l][-12:]
    return r["choices"][0]["message"].get("content") or "", row


def log(row):
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


nonce = f"{int(time.time()) % 100000}-{os.getpid()}"
pos = 0


def take(tokens):
    global pos
    n = int(tokens * 3.55)
    if pos + n > len(corpus):
        pos = 0
    s = corpus[pos: pos + n]
    pos += n
    return s


msgs = [{"role": "user", "content": f"[session {nonce}] Here is a large code base and its documentation. Read it, then reply "
                                    f"with exactly OK.\n\n{take(a.ctx)}"}]
cool(a.cool)
reply, row = ask(msgs, "default")
row.update(label=a.label, kind="build", pipe="default", size=a.ctx)
log(row)
print(f"[{a.label}] build: {row.get('read', '?')} tokens read in {row.get('read_ms', '?')} ms ({row.get('read_tps', '?')} tok/s); "
      f"prompt {row.get('prompt_tokens', '?')}; reply {reply!r}", flush=True)
msgs.append({"role": "assistant", "content": reply})

sizes = [int(s) for s in a.sizes.split(",")]
pipes = a.pipes.split(",")
turn = 0
for rnd in range(a.rounds):
    for size in sizes:
        order = pipes if (rnd + sizes.index(size)) % 2 == 0 else list(reversed(pipes))
        for pipe in order:
            turn += 1
            msgs.append({"role": "user", "content": f"[turn {turn}] More of the code base follows. Reply with exactly OK.\n\n{take(size)}"})
            cool(a.cool)
            reply, row = ask(msgs, pipe)
            msgs.append({"role": "assistant", "content": reply})
            row.update(label=a.label, kind="append", round=rnd, pipe=pipe, size=size, turn=turn)
            log(row)
            plan = row["plan"][-1].split("strata prefill: ", 1)[-1] if row["plan"] else "one chunk (no plan line)"
            print(f"[{a.label}] r{rnd} size {size:5d} pipe {pipe:>7}: {row.get('read', '?')} read in {row.get('read_ms', '?')} ms "
                  f"= {row.get('read_tps', '?')} tok/s (prompt {row.get('prompt_tokens', '?')}, reused {row.get('reused', '?')}); {plan}",
                  flush=True)
            for l in row["timing"]:
                if "GPU timeline" in l:
                    print("    " + l.split("strata prefill timing: ", 1)[-1][:700], flush=True)
