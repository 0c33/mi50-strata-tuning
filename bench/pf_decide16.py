#!/usr/bin/env python3
"""pf_decide16.py - 2026-11-11 window 16: gfx906's own expert kernels in the engine (image k9).
  A : production's config on k9 (MMQ everywhere, as production)
  B : A + STRATA_GCN_SKINNY=1 (launches with <= 24 columns per expert: gcn_skinny) + STRATA_GCN_TILE=1 (mean >= 96: gcn_tile)
Visits A, B, A, B; each: ctx_append (a 140k conversation, appends 512 / 1500 / 4700), cold reads 4k/16k/32k/48k; decode in
each arm's second visit.

  pf_decide16.py pick      -> CAND=pf16-b.json | none
  pf_decide16.py validate  -> DEPLOY=yes|no
B qualifies with: appends (geomean over the three sizes of A's ms per token / B's) >= 1.05 and cold reads (geomean of B/A)
>= 0.98, or cold >= 1.04 and appends >= 0.98; no cold size below 0.95; decode >= 97 % of A's.
validate: + needles 0.4 / 0.7 + smoke + agent >= 4/5.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261111.jsonl"
CTX = R / "ctx-20261111.jsonl"
CHK = S / "logs" / "pf-1111" / "w16.checks"
SIZES = (4096, 16384, 32768, 49152)
ASIZES = (512, 1500, 4700)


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
    return by


def appends(label):
    by = {}
    for r in rows(CTX):
        if r.get("label") == label and r.get("kind") == "append" and r.get("read_ms") and r.get("read"):
            by.setdefault(r["size"], []).append((r["read"], r["read_ms"]))
    return {s: sum(m for _, m in v) / sum(t for t, _ in v) for s, v in by.items()}, by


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


def arm():
    ra, rb = reads("W16-A"), reads("W16-B")
    rat = {s: (sum(rb[s]) / len(rb[s])) / (sum(ra[s]) / len(ra[s])) for s in SIZES if s in ra and s in rb}
    cold = geo(list(rat.values())) if len(rat) == len(SIZES) else None
    (pa, va), (pb, vb) = appends("W16-A"), appends("W16-B")
    arat = {s: pa[s] / pb[s] for s in ASIZES if s in pa and s in pb}
    app = geo(list(arat.values())) if len(arat) == len(ASIZES) else None
    da, db = decode("W16-A-dec"), decode("W16-B-dec")
    ks = [k for k in da if da[k] and db.get(k)]
    d = geo([db[k] / da[k] for k in ks]) if ks else None
    ok = bool(cold and app and d and d >= 0.97 and min(rat.values()) >= 0.95 and
              ((app >= 1.05 and cold >= 0.98) or (cold >= 1.04 and app >= 0.98)))
    txt = (f"B: appends {app and round(app * 100, 1)} % of A's speed (" +
           ", ".join(f"{s}: {pb[s]:.2f} vs {pa[s]:.2f} ms/token" for s in ASIZES if s in arat) +
           f"); cold reads {cold and round(cold * 100, 1)} % (" +
           ", ".join(f"{s // 1024}k {' / '.join(f'{x:.0f}' for x in rb[s])} vs {' / '.join(f'{x:.0f}' for x in ra[s])}" for s in SIZES if s in rat) +
           f"); decode {d and round(d * 100, 1)} % ({ {k: v and round(v, 1) for k, v in db.items()} } vs { {k: v and round(v, 1) for k, v in da.items()} })"
           " -> " + ("qualifies" if ok else "does not qualify"))
    return ok, txt


mode = sys.argv[1]
ok, txt = arm()
if mode == "pick":
    print("  " + txt)
    print("CAND=" + ("pf16-b.json" if ok else "none"))
else:
    why = [txt]
    c = checks()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W16-B-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
