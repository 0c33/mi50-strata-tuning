#!/usr/bin/env python3
"""pf_decide11.py - 2026-11-09 window 11: production P0 against C2 (prefill switches) and C3 (C2 + arena trim, static cache).

  pf_decide11.py pick              -> CAND=pf11-c3.json | pf11-c2.json | none
  pf_decide11.py parking           -> PARKING=ok | no (C3 with --conversation-cache-mib 2048)
  pf_decide11.py validate <cand>   -> DEPLOY=yes|no
An arm qualifies with: geomean over 4k/16k/32k/48k of (its mean of 2 rounds / P0's) >= 1.03, no size < 0.95, decode (its
second round, medians of 3 per prompt) >= 95 % of P0; C3 also needs >= 6 GB of node 1 free after its runs.  C3 is preferred
(RAM for parking) unless C2 reads > 3 % or decodes > 5 % faster.  parking: switches reuse >= 90 %, >= 4 GB free after them.
validate: the candidate's conditions + needles 0.4/0.7 + smoke + agent >= 4/5.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
PK = R / "pk-20261109.jsonl"
CHK = S / "logs" / "pf-1109" / "w11.checks"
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
    return {s: sum(v) / len(v) for s, v in by.items()}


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


def free(tag):
    v = checks().get(f"mem_{tag}", "0,0").split(",")
    return int(v[1]) if len(v) > 1 and v[1] else 0


def arm(name):
    p0, a = reads("W11-P0"), reads(f"W11-{name}")
    rat = {s: a[s] / p0[s] for s in SIZES if s in a and s in p0}
    g = geo(list(rat.values())) if len(rat) == len(SIZES) else None
    dp, da = decode("W11-P0-dec"), decode(f"W11-{name}-dec")
    ks = [k for k in dp if dp[k] and da.get(k)]
    d = geo([da[k] / dp[k] for k in ks]) if ks else None
    ok = bool(g and g >= 1.03 and min(rat.values()) >= 0.95 and d and d >= 0.95)
    fr = free(f"W11-{name}-r2")
    if name == "C3" and fr < 6144:
        ok = False
    txt = (f"{name}: prefill {g and round(g * 100, 1)} % of P0 (" +
           ", ".join(f"{s // 1024}k {a[s]:.0f} vs {p0[s]:.0f}" for s in SIZES if s in rat) +
           f"); decode {d and round(d * 100, 1)} % ({da} vs {dp}); node1 free after its runs {fr} MB -> " +
           ("qualifies" if ok else "does not qualify"))
    return ok, g or 0.0, d or 0.0, txt


def pick():
    o2, g2, d2, t2 = arm("C2")
    o3, g3, d3, t3 = arm("C3")
    print("  " + t2)
    print("  " + t3)
    if o3 and not (o2 and (g2 > 1.03 * g3 or d2 > 1.05 * d3)):
        return "pf11-c3.json"
    if o2:
        return "pf11-c2.json"
    return "none"


def parking():
    sw = [r for r in rows(PK) if r.get("label") in ("W11-C3P", "W11-C3P3") and r.get("round", 0) > 0 and r.get("prompt_tokens")]
    reuse = sum(r.get("reused") or 0 for r in sw) / max(1, sum(r["prompt_tokens"] for r in sw)) if sw else 0.0
    wall = sum(r["wall_s"] for r in sw) / len(sw) if sw else None
    fr = free("W11-C3P-after")
    ok = bool(sw) and reuse >= 0.90 and fr >= 4096
    print(f"  parking: {len(sw)} switches, reused {reuse * 100:.0f} %, mean wall {wall and round(wall, 1)} s, node1 free after {fr} MB")
    return ok


mode = sys.argv[1]
if mode == "pick":
    print("CAND=" + pick())
elif mode == "parking":
    print("PARKING=" + ("ok" if parking() else "no"))
else:
    cand = sys.argv[2] if len(sys.argv) > 2 else "none"
    if cand == "none":
        print("DEPLOY=no (no candidate)")
        sys.exit(0)
    name = "C3" if cand.startswith("pf11-c3") else "C2"
    ok, g, d, txt = arm(name)
    why = [txt]
    if cand == "pf11-c3p.json":
        pk_ok = parking()
        ok = ok and pk_ok
        why.append("parking " + ("ok" if pk_ok else "NOT ok"))
    c = checks()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W11-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
