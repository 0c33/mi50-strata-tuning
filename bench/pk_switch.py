#!/usr/bin/env python3
"""pk_switch.py - conversation switching against a Strata server (2026-11-09 memory work): does a parked
conversation come back without re-reading its prompt, and how long does a switch take?

  pk_switch.py <url> <model> <label> [--tokens 12000] [--convs 2] [--rounds 3] [--out results/pk-20261109.jsonl]

Each conversation is its own document (its own slice of the docs corpus, with a nonce).  Round 0 opens every
conversation; each later round adds one follow-up question to each conversation in turn, so every request after the
first switches conversations.  The engine's own line ("prompt N tokens = R reused + K read in X ms") gives the reuse;
the wall time includes whatever parking/restoring cost.  Thinking off, greedy, short answers.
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
ap.add_argument("--tokens", type=int, default=12000)
ap.add_argument("--convs", type=int, default=2)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--gen", type=int, default=24)
ap.add_argument("--out", default="/root/strata-ab/results/pk-20261109.jsonl")
ap.add_argument("--log", default="/root/strata-ab/logs/strata-engine.log")
a = ap.parse_args()

docs = sorted(glob.glob("/root/strata-ab/src/Strata-0212/docs/*.md")) + sorted(glob.glob("/root/strata-ab/src/Strata-0212/src/prefill/*.cpp"))
corpus = "\n\n".join(open(p, encoding="utf-8", errors="replace").read() for p in docs)
RX = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
QUESTIONS = ["Name one detail from the text in five words.", "Which number appears first in the text?",
             "Give the text a short title.", "Name one function or file mentioned.", "One word: is it code or prose?"]
nonce = f"{int(time.time()) % 100000}-{os.getpid()}"
span = int(a.tokens * 3.55)
convs = []
for c in range(a.convs):
    body = corpus[c * span: (c + 1) * span]
    convs.append([{"role": "user", "content": f"[conversation {c} {nonce}] Read this text, then answer briefly.\n{body}\n\nWhat is it about, in one sentence?"}])


def ask(msgs):
    req = {"model": a.model, "messages": msgs, "max_tokens": a.gen, "temperature": 0, "stream": False,
           "chat_template_kwargs": {"enable_thinking": False}}
    pos = os.path.getsize(a.log) if os.path.exists(a.log) else 0
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(
        a.url + "/v1/chat/completions", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}),
        timeout=1800).read())
    wall = time.time() - t0
    time.sleep(0.5)
    with open(a.log, encoding="utf-8", errors="replace") as f:
        f.seek(pos)
        new = f.read()
    return r, wall, new


rows = []
for rnd in range(a.rounds):
    for c in range(a.convs):
        if rnd > 0:
            convs[c].append({"role": "user", "content": QUESTIONS[(rnd - 1 + c) % len(QUESTIONS)]})
        r, wall, new = ask(convs[c])
        text = (r.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        convs[c].append({"role": "assistant", "content": text})
        row = {"label": a.label, "round": rnd, "conv": c, "wall_s": round(wall, 2), "usage": r.get("usage")}
        m = RX.findall(new)
        if m:
            n, reused, read, ms = map(int, m[-1])
            row.update(prompt_tokens=n, reused=reused, read=read, read_ms=ms)
        park = [l.strip()[:200] for l in new.splitlines() if re.search(r"park|restor|conversation cache", l, re.I)]
        if park:
            row["park_lines"] = park[-4:]
        rows.append(row)
        print(f"[{a.label}] round {rnd} conv {c}: wall {wall:6.1f} s, prompt {row.get('prompt_tokens')} = "
              f"{row.get('reused')} reused + {row.get('read')} read in {row.get('read_ms')} ms"
              + (f" | {park[-1][:120]}" if park else ""), flush=True)
with open(a.out, "a") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
sw = [r for r in rows if r["round"] > 0]
if sw:
    print(f"[{a.label}] switches: mean wall {sum(r['wall_s'] for r in sw) / len(sw):.1f} s, "
          f"mean reused {sum(r.get('reused') or 0 for r in sw) / len(sw):.0f} of {sum(r.get('prompt_tokens') or 0 for r in sw) / len(sw):.0f}")
