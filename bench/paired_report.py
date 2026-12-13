#!/usr/bin/env python3
"""paired_report.py - turns.py --paired rows: per arm, the geomean of its per-turn tok/s ratio to the reference arm (the
same prompt each turn), its total tok/s, ms/window and misses per layer-window.
  paired_report.py <label> [reference arm, default 'default']"""
import json, math, re, sys
from collections import defaultdict
label = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "default"
rows = [json.loads(l) for l in open("/root/strata-ab/results/turns-20261111.jsonl") if l.strip()]
rows = [r for r in rows if r.get("label") == label and r.get("kind") == "decode" and r.get("paired") and r.get("gen_ms")]
by = defaultdict(dict)
for r in rows: by[r["turn"]][r["arm"]] = r
TIM = re.compile(r"([\d.]+) ms/window.*CPU experts ([\d.]+) .*PCIe ([\d.]+)")
def win(r):
    for t in r.get("timing", []):
        m = TIM.search(t) if "decode timing" in t else None
        if m: return float(m.group(1)), float(m.group(2)) + float(m.group(3))
    return None, None
arms = sorted({a for d in by.values() for a in d})
for arm in arms:
    rs = [d[arm] for d in by.values() if arm in d]
    g = sum(r["gen"] for r in rs); ms = sum(r["gen_ms"] for r in rs)
    q = [d[arm]["gen_tps"] / d[ref]["gen_tps"] for d in by.values() if arm in d and ref in d and d[ref]["gen"] >= 32 and d[arm]["gen"] >= 32]
    gm = math.exp(sum(map(math.log, q)) / len(q)) if q else float("nan")
    w = [win(r) for r in rs]; w = [x for x in w if x[0] is not None]
    print(f"{label} {arm:>18}: {len(rs)} turns, {1000 * g / max(ms, 1):5.1f} tok/s, x{gm:.3f} vs {ref} (turns {[round(x, 3) for x in q]}), "
          f"{sum(x[0] for x in w) / max(len(w), 1):.1f} ms/window, {sum(x[1] for x in w) / max(len(w), 1):.2f} misses/layer-window")
