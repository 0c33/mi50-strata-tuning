#!/usr/bin/env python3
"""dec_report.py - summarize dec_ctx.py rows (results/dec-20261111.jsonl): per label and arm the decode speed, the window
breakdown of STRATA_DECODE_TIMING (ms/window) and each stage's GPU phases (ms/window), means over the arm's turns.

  dec_report.py [labels...]
"""
import collections
import json
import re
import sys
from pathlib import Path

rows = [json.loads(l) for l in Path("/root/strata-ab/results/turns-20261111.jsonl").read_text().splitlines() if l.strip()]
want = set(sys.argv[1:])
TIM = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = (.*)")
NUM = re.compile(r"([A-Za-z][A-Za-z0-9 +/\-()\[\]]*?) ([\d.]+)(?= |;|$|\)|\])")
by = collections.defaultdict(list)
for r in rows:
    if r.get("kind") != "decode" or (want and r.get("label") not in want):
        continue
    by[(r["label"], r["arm"])].append(r)
for (label, arm), rs in sorted(by.items()):
    g = sum(r.get("gen", 0) for r in rs); ms = sum(r.get("gen_ms", 0) for r in rs)
    acc = sum(r.get("drafts_accepted", 0) for r in rs); dr = sum(r.get("drafts", 0) for r in rs)
    ctx = sum(r.get("prompt_tokens", 0) for r in rs) / max(1, len(rs))
    print(f"== {label} {arm}: {len(rs)} turns at ~{ctx / 1000:.0f}k context: {g} tokens at {1000 * g / max(ms, 1):.1f} tok/s; "
          f"drafts {acc}/{dr} = {100 * acc / max(dr, 1):.0f} %")
    win = collections.defaultdict(list)
    stages = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        for l in r.get("timing", []):
            m = TIM.search(l)
            if m:
                win["windows"].append(float(m.group(1))); win["T"].append(float(m.group(2)))
                win["tokens/window"].append(float(m.group(3))); win["ms/window"].append(float(m.group(4)))
                for k, v in re.findall(r"([a-zA-Z/\- ]+?) ([\d.]+)", m.group(5)):
                    win[k.strip()].append(float(v))
            if "decode GPU stages" in l:
                st = "stage 1" if "stage 1" in l else "stage 0"
                body = l.split("(ms/window):", 1)[-1]
                for part in body.split("|"):
                    if "total" in part and "windows" in part:   # the line's own total ("total X ms/window over N windows")
                        continue
                    kind = "QSA" if "QSA layers" in part else "GDN"
                    for k, v in re.findall(r"([a-zA-Z0-9+/\-() ]+?) ([\d.]+)", part.split(":", 1)[-1]):
                        stages[st][kind + ": " + k.strip()].append(float(v))
    if win:
        keys = ["ms/window", "tokens/window", "T", "adapt wait", "verify", "GPU-reach wait", "per-layer host", "CPU", "stage",
                "commit/emit", "draft"]
        print("   window: " + ", ".join(f"{k} {sum(win[k]) / len(win[k]):.2f}" for k in keys if win.get(k)))
    for st in sorted(stages):
        items = sorted(((sum(v) / len(v), k) for k, v in stages[st].items()), reverse=True)
        tot = sum(x for x, _ in items)
        print(f"   {st} GPU {tot:.1f} ms/window: " + ", ".join(f"{k} {x:.2f}" for x, k in items[:14]))
