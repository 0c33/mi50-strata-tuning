#!/usr/bin/env python3
"""pf_decide10.py - 2026-11-09 window 10: production (P0) against the combined candidate (C, CP with parking).

  pf_decide10.py pick       -> CAND=pf10-cp.json | none, with the reasons
  pf_decide10.py validate   -> DEPLOY=yes|no (reasons)
pick: per size the MEAN of the two rounds' cold reads; C/P0 geomean over 4k/16k/32k/48k >= 1.03 and no size below 0.95;
decode (each arm's second round, medians of 3 per prompt) C >= 95 % of P0; node 1 >= 6 GB free after C's runs (the arena
trim); CP's conversation switches reuse >= 90 % of their prompts.  validate: pick + needles 0.4/0.7 + smoke + agent >= 4/5.
"""
import json
import math
import os
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
PK = R / "pk-20261109.jsonl"
W = os.environ.get("WTAG", "W10")
CHK = S / "logs" / "pf-1109" / f"{W.lower()}.checks"
SIZES = (4096, 16384, 32768, 49152)


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def geo(v):
    v = [x for x in v if x]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def reads(label):
    by = {}
    for r in rows(PF):
        if r.get("label") == label and r.get("read_tps") and r.get("reused", 1) < 64:
            by.setdefault(r["size"], []).append(r["read_tps"])
    return {s: (sum(v) / len(v), v) for s, v in by.items()}


def decode(tag):
    rs = rows(R / f"{tag}.jsonl")
    return {t: med([r["decode_tps"] for r in rs if r.get("mode") == "decode" and r.get("target") == t
                    and r.get("completion_tokens", 0) > 64 and r.get("decode_tps")])
            for t in (4096, "codegen", "codeedit")}


def checks():
    c = {}
    if CHK.exists():
        for line in CHK.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                c[k.strip()] = v.strip()
    return c


def free(c, tag):
    v = c.get(f"mem_{tag}", "0,0").split(",")
    return int(v[1]) if len(v) > 1 and v[1] else 0


def pick():
    ok, why = True, []
    p0, cc = reads(f"{W}-P0"), reads(f"{W}-C")
    ratios = {}
    for s in SIZES:
        if s in p0 and s in cc:
            ratios[s] = cc[s][0] / p0[s][0]
    g = geo(list(ratios.values())) if len(ratios) == len(SIZES) else None
    if g is None or g < 1.03 or min(ratios.values()) < 0.95:
        ok = False
    why.append("prefill C/P0 " + (f"{g * 100:.1f} %" if g else "?") + ": " +
               ", ".join(f"{s // 1024}k {cc[s][0]:.0f} vs {p0[s][0]:.0f} ({ratios[s] * 100:.0f} %; C {cc[s][1]}, P0 {p0[s][1]})"
                         for s in SIZES if s in ratios))
    da, dc = decode(f"{W}-P0-dec"), decode(f"{W}-C-dec")
    ks = [k for k in da if da[k] and dc.get(k)]
    rd = geo([dc[k] / da[k] for k in ks]) if ks else None
    if rd is None or rd < 0.95:
        ok = False
    why.append(f"decode C {rd and round(rd * 100, 1)} % of P0 ({dc} vs {da})")
    c = checks()
    fc, fp, fcp = free(c, f"{W}-C-r2"), free(c, f"{W}-P0-r2"), free(c, f"{W}-CP-after")
    if fc < 6144:
        ok = False
    why.append(f"node1 free after the runs: P0 {fp} MB, C {fc} MB, CP after the switches {fcp} MB")
    sw = [r for r in rows(PK) if r.get("label") in (f"{W}-CP", f"{W}-CP3") and r.get("round", 0) > 0 and r.get("prompt_tokens")]
    reuse = sum(r.get("reused") or 0 for r in sw) / max(1, sum(r["prompt_tokens"] for r in sw)) if sw else 0.0
    wall = sum(r["wall_s"] for r in sw) / len(sw) if sw else None
    if not sw or reuse < 0.90:
        ok = False
    why.append(f"switches {len(sw)}: reused {reuse * 100:.0f} %, mean wall {wall and round(wall, 1)} s")
    tb = [r for r in rows(PF) if r.get("label") == f"{W}-P0-ref"]
    tc = [r for r in rows(PF) if r.get("label") == f"{W}-C-ref"]
    if tb and tc:
        a = (tb[-1].get("reasoning") or "") + "|" + (tb[-1].get("text") or "")
        b = (tc[-1].get("reasoning") or "") + "|" + (tc[-1].get("text") or "")
        n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        why.append(f"greedy 8k reference: identical for the first {n} of {len(a)} characters")
    return ok, why


ok, why = pick()
if sys.argv[1] == "pick":
    for w in why:
        print("  " + w)
    print(f"CAND=pf10{W[3:].lower()}-cp.json" if ok else "CAND=none")
else:
    c = checks()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / f"agent-{W}-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
