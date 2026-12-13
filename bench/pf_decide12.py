#!/usr/bin/env python3
"""pf_decide12.py - 2026-11-09 window 12: production P0 against B (k7 + batched expert copies) and TX (k7 + trim v2:
the handed-back experts locked in VRAM, a re-read one registered again; TX = TB with the batch, or T without it when the
copy microbenchmark showed no gain and B was not run).

  pf_decide12.py pick              -> BATCH=yes|no, TRIM=yes|no, CAND=pf12-tb.json | pf12-t.json | pf12-b.json | none
  pf_decide12.py parking           -> PARKING=ok | no (the candidate with --conversation-cache-mib 4096, two switch tests)
  pf_decide12.py validate <cand>   -> DEPLOY=yes|no
Per size the mean of each arm's two alternating rounds of cold reads; decode = each arm's second round (medians of 3 per
prompt), geomean over the three prompts.
  B qualifies : prefill geomean >= 1.02 of P0, no size < 0.95, decode >= 0.96.
  TX qualifies: prefill geomean >= 0.98 of P0, no size < 0.93, decode >= 0.96, node 1 >= 6 GB free after its runs.
  parking     : >= 90 % of the switched prompts reused, >= 3 GB of node 1 free after the switches.
  validate    : the candidate's own rule + needles 0.4 / 0.7 + smoke + agent >= 4/5.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
PK = R / "pk-20261109.jsonl"
CHK = S / "logs" / "pf-1109" / "w12.checks"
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
    p0, a = reads("W12-P0"), reads(f"W12-{name}")
    if not a:
        return False, 0.0, 0.0, f"{name}: not run"
    rat = {s: a[s] / p0[s] for s in SIZES if s in a and s in p0}
    g = geo(list(rat.values())) if len(rat) == len(SIZES) else None
    dp, da = decode("W12-P0-dec"), decode(f"W12-{name}-dec")
    ks = [k for k in dp if dp[k] and da.get(k)]
    d = geo([da[k] / dp[k] for k in ks]) if ks else None
    fr = free(f"W12-{name}-r2")
    if name == "B":
        ok = bool(g and g >= 1.02 and min(rat.values()) >= 0.95 and d and d >= 0.96)
    else:
        ok = bool(g and g >= 0.98 and min(rat.values()) >= 0.93 and d and d >= 0.96 and fr >= 6144)
    txt = (f"{name}: prefill {g and round(g * 100, 1)} % of P0 (" +
           ", ".join(f"{s // 1024}k {a[s]:.0f} vs {p0[s]:.0f}" for s in SIZES if s in rat) +
           f"); decode {d and round(d * 100, 1)} % ({da} vs {dp}); node1 free after its runs {fr} MB (P0 {free('W12-P0-r2')} MB)"
           f" -> " + ("qualifies" if ok else "does not qualify"))
    return ok, g or 0.0, d or 0.0, txt


def tarm():
    return "TB" if reads("W12-TB") else "T"


def pick():
    ob, gb, db, tb = arm("B")
    ot, gt, dt, tt = arm(tarm())
    print("  " + tb)
    print("  " + tt)
    batch = ob
    trim = ot
    if tarm() == "TB" and trim and not batch:
        # TB qualified with a batch that did not: the trim alone (T = TB without STRATA_PREFILL_COPY_BATCH)
        cand = "pf12-t.json"
    elif trim:
        cand = "pf12-tb.json" if tarm() == "TB" else "pf12-t.json"
    elif batch:
        cand = "pf12-b.json"
    else:
        cand = "none"
    print("BATCH=" + ("yes" if batch else "no"))
    print("TRIM=" + ("yes" if trim else "no"))
    print("CAND=" + cand)


def parking():
    sw = [r for r in rows(PK) if r.get("label") in ("W12-CP", "W12-CP3") and r.get("round", 0) > 0 and r.get("prompt_tokens")]
    reuse = sum(r.get("reused") or 0 for r in sw) / max(1, sum(r["prompt_tokens"] for r in sw)) if sw else 0.0
    wall = sum(r["wall_s"] for r in sw) / len(sw) if sw else None
    fr = free("W12-CP-after")
    ok = bool(sw) and reuse >= 0.90 and fr >= 3072
    print(f"  parking: {len(sw)} switches, reused {reuse * 100:.0f} %, mean wall {wall and round(wall, 1)} s, node1 free after {fr} MB")
    return ok


mode = sys.argv[1]
if mode == "pick":
    pick()
elif mode == "parking":
    print("PARKING=" + ("ok" if parking() else "no"))
else:
    cand = sys.argv[2] if len(sys.argv) > 2 else "none"
    if cand == "none":
        print("DEPLOY=no (no candidate)")
        sys.exit(0)
    why = []
    ok = True
    if cand.startswith("pf12-b"):
        o, g, d, txt = arm("B")
        ok = ok and o
        why.append(txt)
    else:
        o, g, d, txt = arm(tarm())
        ok = ok and o
        why.append(txt)
        if "-tb" in cand:
            o2, _, _, t2 = arm("B")
            ok = ok and o2
            why.append(t2)
    if cand.endswith("p.json"):
        pk_ok = parking()
        ok = ok and pk_ok
        why.append("parking " + ("ok" if pk_ok else "NOT ok"))
    c = checks()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W12-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
