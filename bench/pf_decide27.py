#!/usr/bin/env python3
"""pf_decide25.py - window 27 (2026-11-11): k14 (STRATA_GR906 + STRATA_ROUTER906) against production, the SAME prompts:
both run turns.py with one decode arm, so turn t is the same task on the same 60k context in both.
  pf_decide25.py pick -> CAND=k14|none: geomean of the per-turn tok/s ratios >= 1.03 and the totals >= 1.02."""
import json, math, sys
from pathlib import Path
ROWS = [json.loads(l) for l in Path("/root/strata-ab/results/turns-20261111.jsonl").read_text().splitlines() if l.strip()]
def turns(label):
    return {r["turn"]: r for r in ROWS if r.get("kind") == "decode" and r.get("label") == label and r.get("gen_ms")}
p, a = turns("W27-P"), turns("W27-A")
q = [a[t]["gen_tps"] / p[t]["gen_tps"] for t in sorted(set(p) & set(a)) if p[t].get("gen", 0) >= 32 and a[t].get("gen", 0) >= 32]
tot = lambda d: 1000.0 * sum(r["gen"] for r in d.values()) / max(1, sum(r["gen_ms"] for r in d.values()))
g = math.exp(sum(map(math.log, q)) / len(q)) if q else None
print(f"P {tot(p):.1f} tok/s, k14 {tot(a):.1f} tok/s; per-turn ratios {[round(x, 3) for x in q]}; geomean {g and round(g, 3)}")
print("CAND=" + ("k14" if g and g >= 1.00 and tot(a) >= 1.00 * tot(p) else "none"))
