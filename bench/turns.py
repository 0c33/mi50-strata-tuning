#!/usr/bin/env python3
"""turns.py - 2026-11-11: agent turns on ONE long conversation, two studies on the same context (one server, one build):

  1. appends: each turn appends --sizes tokens and generates 8; per-request arms (--append-arms, strata_tune keys, e.g.
     gcn=0,gcn=1) alternate inside each size, the order flipping every round, so every arm sees the context grow evenly
  2. decode: each turn asks for code about the text and generates up to --gen tokens (thinking off, greedy); the
     --decode-arms (e.g. default,spec_min_p=0.3,spec_min_p=0.7,pcie_frac=0.4) rotate turn by turn
  then (--short-ctx > 0) a new conversation of that size and the same decode turns, default arm only: what the context costs

  turns.py <url> <model> <label> [--ctx 100000] [--sizes 300,700,1500,3000] [--append-arms gcn=0,gcn=1] [--rounds 2]
           [--decode-arms default] [--decode-turns 2] [--gen 400] [--short-ctx 4000] [--out results/turns-20261111.jsonl]
Every row: the engine's own numbers ("prompt N tokens = R reused + K read in X ms, G generated in Y ms, drafts accepted
A of D") and, with STRATA_PREFILL_TIMING=1 / STRATA_DECODE_TIMING=1 in the engine, its phase lines.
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
ap.add_argument("--sizes", default="300,700,1500,3000")
ap.add_argument("--append-arms", default="gcn=0,gcn=1")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--decode-arms", default="default")
ap.add_argument("--decode-turns", type=int, default=2)
ap.add_argument("--gen", type=int, default=400)
ap.add_argument("--short-ctx", type=int, default=4000)
ap.add_argument("--out", default="/root/strata-ab/results/turns-20261111.jsonl")
ap.add_argument("--log", default="/root/strata-ab/logs/strata-engine.log")
ap.add_argument("--cool", type=float, default=55.0)
# 2026-11-11: --paired: every decode turn asks the SAME prompt once per arm (the conversation keeps the first arm's reply), so
# per-request arms compare on identical prompts and the same expert cache; --switch-file: an arm "sw:<text>" writes <text>
# to the engine's STRATA_PIPELINE_SWITCH file before its request (e.g. "sw:theta=0.4"; "sw:" restores an empty file)
ap.add_argument("--paired", action="store_true")
ap.add_argument("--switch-file", default="")
a = ap.parse_args()
# per-label overrides (a window script already running cannot be edited): bench/turns.override.json {"LABEL": {...}}
try:
    _ov = json.load(open("/root/strata-ab/bench/turns.override.json")).get(a.label, {})
except (OSError, ValueError):
    _ov = {}
for _k, _v in _ov.items():
    setattr(a, _k, _v)
if _ov:
    print(f"[{a.label}] overrides: {_ov}", flush=True)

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


def tune_of(arm):
    # "default", "pp=X" (presence penalty), or strata_tune keys joined by '+': "cpuasync=1+pcie_frac=1.0"
    if arm == "default" or arm.startswith("pp=") or arm.startswith("sw:"):
        return None
    t = {}
    for part in arm.split("+"):
        k, v = part.split("=")
        t[k] = int(v) if k in ("gcn", "cpuasync", "fs") else float(v)
    return t


def ask(messages, arm, max_tokens):
    # presence_penalty 0 unless the arm says pp=X: with thinking off the server's model-card default would add 1.5, and
    # a penalty makes the engine decode serially (the two cards not overlapped) - the user's agents decode pipelined
    pp = float(arm.split("=")[1]) if arm.startswith("pp=") else 0.0
    if a.switch_file:
        with open(a.switch_file, "w") as f:
            f.write(arm[3:] if arm.startswith("sw:") else "")
    req = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False,
           "presence_penalty": pp, "chat_template_kwargs": {"enable_thinking": False}}
    t = tune_of(arm)
    if t:
        req["strata_tune"] = t
    pos = os.path.getsize(a.log) if os.path.exists(a.log) else 0
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(
        a.url + "/v1/chat/completions", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}),
        timeout=900).read())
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
    row["plan"] = [l for l in new.splitlines() if "tokens in" in l and "chunks over" in l][-2:]
    row["timing"] = [l for l in new.splitlines() if "prefill timing" in l or "decode timing" in l or "decode GPU stages" in l
                     or "hit rate" in l or "KV streaming" in l][-14:]
    return r["choices"][0]["message"].get("content") or "", row


def log(row):
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


pos = 0


def take(tokens):
    global pos
    n = int(tokens * 3.55)
    if pos + n > len(corpus):
        pos = 0
    s = corpus[pos: pos + n]
    pos += n
    return s


def build(ctx, tag):
    nonce = f"{int(time.time()) % 100000}-{os.getpid()}-{tag}"
    msgs = [{"role": "user", "content": f"[session {nonce}] Here is a large code base and its documentation. Read it, then "
                                        f"reply with exactly OK.\n\n{take(ctx)}"}]
    cool(a.cool)
    reply, row = ask(msgs, "default", 4)
    row.update(label=a.label, kind="build", arm="default", size=ctx, ctx=tag)
    log(row)
    print(f"[{a.label}] build {tag}: {row.get('read', '?')} tokens read in {row.get('read_ms', '?')} ms "
          f"({row.get('read', 0) / max(row.get('read_ms', 1), 1) * 1000:.1f} tok/s); reply {reply!r}", flush=True)
    msgs.append({"role": "assistant", "content": reply})
    return msgs


def decode_turns(msgs, arms, turns, tag):
    if a.paired:
        for turn in range(turns):
            task = TASKS[turn % len(TASKS)]
            order = arms if turn % 2 == 0 else list(reversed(arms))   # who goes first alternates
            first = None
            for arm in order:
                cool(a.cool)
                reply, row = ask(msgs + [{"role": "user", "content": task}], arm, a.gen)
                row.update(label=a.label, kind="decode", arm=arm, turn=turn, ctx=tag, paired=True)
                log(row)
                print(f"[{a.label}] paired {tag} t{turn} {arm:>16}: {row.get('gen', '?')} tokens at {row.get('gen_tps', '?')} tok/s "
                      f"(drafts {row.get('drafts_accepted', '?')}/{row.get('drafts', '?')}), prompt {row.get('prompt_tokens', '?')}",
                      flush=True)
                for l in row["timing"]:
                    if "decode timing" in l or "GPU stages" in l:
                        print("    " + l.split("strata ", 1)[-1][:700], flush=True)
                if first is None:
                    first = reply
            msgs.append({"role": "user", "content": task})
            msgs.append({"role": "assistant", "content": first})
        return
    for turn in range(turns):
        for i in range(len(arms)):
            arm = arms[(i + turn) % len(arms)]
            task = TASKS[(turn * len(arms) + i) % len(TASKS)]
            msgs.append({"role": "user", "content": task})
            cool(a.cool)
            reply, row = ask(msgs, arm, a.gen)
            msgs.append({"role": "assistant", "content": reply})
            row.update(label=a.label, kind="decode", arm=arm, turn=turn, ctx=tag)
            log(row)
            print(f"[{a.label}] decode {tag} t{turn} {arm:>16}: {row.get('gen', '?')} tokens at {row.get('gen_tps', '?')} tok/s "
                  f"(drafts {row.get('drafts_accepted', '?')}/{row.get('drafts', '?')}), prompt {row.get('prompt_tokens', '?')}",
                  flush=True)
            for l in row["timing"]:
                if "decode timing" in l or "GPU stages" in l:
                    print("    " + l.split("strata ", 1)[-1][:700], flush=True)


msgs = build(a.ctx, "long")
sizes = [int(s) for s in a.sizes.split(",")]
arms = a.append_arms.split(",")
turn = 0
for rnd in range(a.rounds):
    for si, size in enumerate(sizes):
        order = arms if (rnd + si) % 2 == 0 else list(reversed(arms))
        for arm in order:
            turn += 1
            msgs.append({"role": "user", "content": f"[turn {turn}] More of the code base follows. Reply with exactly OK.\n\n{take(size)}"})
            cool(a.cool)
            reply, row = ask(msgs, arm, 8)
            msgs.append({"role": "assistant", "content": reply})
            row.update(label=a.label, kind="append", round=rnd, arm=arm, size=size, turn=turn)
            log(row)
            gl = [l for l in row["timing"] if "GPU timeline" in l]
            gemm = ""
            if gl:
                mm = re.findall(r"gemm (gate/up|down) (\d+)", gl[0])
                gemm = " gemm " + "+".join(f"{v}" for _, v in mm) + " ms (card 0)"
            print(f"[{a.label}] r{rnd} size {size:5d} {arm:>6}: {row.get('read', '?')} read in {row.get('read_ms', '?')} ms "
                  f"= {row.get('read', 0) / max(row.get('read_ms', 1), 1) * 1000:.1f} tok/s (prompt {row.get('prompt_tokens', '?')}, "
                  f"reused {row.get('reused', '?')}){gemm}", flush=True)
decode_turns(msgs, a.decode_arms.split(","), a.decode_turns, "long")
if a.short_ctx > 0:
    short = build(a.short_ctx, "short")
    decode_turns(short, ["default"], a.decode_turns, "short")
