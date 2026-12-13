#!/usr/bin/env python3
"""pf_decide18.py - 2026-11-11 window 18: the gfx906 append kernel (gcn_skinny, image k10) per request on one server.
  appends : turns.py's appends at ~100k context, arm gcn=0 (MMQ, as production) against gcn=1 (gcn_skinny), 2 rounds
  pick     -> CAND=yes|no: gcn=1's speed (ms per token, per size over the rounds) >= 105 % of gcn=0's as a geomean over
              the sizes, no size below 97 %
  validate -> DEPLOY=yes|no: pick + needles 0.4 / 0.7 + smoke + agent >= 4/5 (the server's default was gcn_skinny on)
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
T = R / "turns-20261111.jsonl"
CHK = S / "logs" / "pf-1111" / "w18.checks"


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def geo(v):
    v = [x for x in v if x]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def per_size(label, arm):
    by = {}
    for r in rows(T):
        if r.get("label") == label and r.get("kind") == "append" and r.get("arm") == arm and r.get("read_ms") and r.get("read"):
            by.setdefault(r["size"], []).append((r["read"], r["read_ms"]))
    return {s: sum(m for _, m in v) / sum(t for t, _ in v) for s, v in by.items()}, by


def pick():
    (pa, va), (pb, vb) = per_size("W18", "gcn=0"), per_size("W18", "gcn=1")
    sizes = sorted(set(pa) & set(pb))
    rat = {s: pa[s] / pb[s] for s in sizes}
    g = geo(list(rat.values())) if rat else None
    ok = bool(g and g >= 1.05 and min(rat.values()) >= 0.97)
    txt = ("appends gcn=1 vs gcn=0: " + ", ".join(f"{s}: {pb[s]:.2f} vs {pa[s]:.2f} ms/token ({100 * rat[s]:.0f} %)" for s in sizes) +
           f"; geomean {g and round(100 * g, 1)} % -> " + ("qualifies" if ok else "does not qualify"))
    return ok, txt


mode = sys.argv[1]
ok, txt = pick()
if mode == "pick":
    print("  " + txt)
    print("CAND=" + ("yes" if ok else "no"))
else:
    why = [txt]
    c = {}
    if CHK.exists():
        for line in CHK.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                c[k.strip()] = v.strip()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W18-B-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
