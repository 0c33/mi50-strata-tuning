#!/usr/bin/env python3
"""pf_decide24.py - window 24 (2026-11-11): STRATA_CPU_ASYNC on the k11 server against the same server with cpuasync=0
(per request, same conversation) and against production (P, k7/prod7, the same 60k-token workload just before).

  pf_decide24.py pick      -> CAND=async|none and the numbers
Rule (k12c: async + gr906): its default arm >= 1.05 x production's decode (tokens / time over all its turns) and
async >= 1.00 x the paired cpuasync=0 turns (geomean of per-turn ratios).
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROWS = [json.loads(l) for l in Path("/root/strata-ab/results/turns-20261111.jsonl").read_text().splitlines() if l.strip()]


def arm_rows(label, arm):
    return [r for r in ROWS if r.get("kind") == "decode" and r.get("label") == label and r.get("arm") == arm and r.get("gen_ms")]


def tps(rs):
    g = sum(r["gen"] for r in rs); ms = sum(r["gen_ms"] for r in rs)
    return 1000.0 * g / ms if ms else None


def paired(label, a, b):
    by = defaultdict(dict)
    for r in ROWS:
        if r.get("kind") == "decode" and r.get("label") == label and r.get("gen_ms") and r.get("gen", 0) >= 32:
            by[r["turn"]][r["arm"]] = r["gen_tps"]
    q = [v[a] / v[b] for v in by.values() if a in v and b in v]
    return (math.exp(sum(map(math.log, q)) / len(q)), len(q)) if q else (None, 0)


mode = sys.argv[1] if len(sys.argv) > 1 else "pick"
if mode == "pick":
    p = tps(arm_rows("W24-P", "default"))
    a = tps(arm_rows("W24-A", "default"))
    a0 = tps(arm_rows("W24-A", "cpuasync=0"))
    ap = tps(arm_rows("W24-A", "pcie_frac=1.0"))
    pr, n = paired("W24-A", "default", "cpuasync=0")
    fmt = lambda x: f"{x:.1f}" if x else "?"
    print(f"production P {fmt(p)} tok/s; k11 async {fmt(a)}, cpuasync=0 {fmt(a0)}, async+pcie_frac=1.0 {fmt(ap)}; "
          f"paired async/off {pr and round(pr, 3)} over {n} turns")
    ok = bool(a and p and pr and pr >= 1.00 and a >= 1.05 * p)
    print("CAND=" + ("async" if ok else "none"))
