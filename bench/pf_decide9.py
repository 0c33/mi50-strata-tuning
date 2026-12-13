#!/usr/bin/env python3
"""pf_decide9.py - 2026-11-09 window 9: the expert arena trim (STRATA_ARENA_TRIM) and parking back on.

  pf_decide9.py pick       -> CAND=pf9-tp.json | none, with the reasons
  pf_decide9.py validate   -> DEPLOY=yes|no (reasons)
pick: T (trim) reads >= 97 % of A (geomean of 4k/16k/32k), decodes >= 95 % of A, node 1 keeps >= 6 GB free after T's runs,
and TP's conversation switches reuse >= 90 % of their prompts with >= 4 GB of node 1 free after them.
validate: pick's conditions, needles 0.4/0.7 + smoke pass, agent >= 4/5.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
PK = R / "pk-20261109.jsonl"
CHK = S / "logs" / "pf-1109" / "w9.checks"
SIZES = (4096, 16384, 32768)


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
    return {s: med(v) for s, v in by.items()}


def pf(label):
    d = reads(label)
    return geo([d.get(s) for s in SIZES]) if all(d.get(s) for s in SIZES) else None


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


def mem_free(c, tag):
    v = c.get(f"mem_{tag}", "0,0").split(",")
    return int(v[1]) if len(v) > 1 and v[1] else 0


def pick_ok():
    why, ok = [], True
    a, t = pf("W9-A"), pf("W9-T")
    rp = t / a if a and t else None
    if rp is None or rp < 0.97:
        ok = False
    why.append(f"prefill T {rp and round(rp * 100, 1)} % of A ({reads('W9-T')} vs {reads('W9-A')})")
    da, dt = decode("W9-A-dec"), decode("W9-T-dec")
    ks = [k for k in da if da[k] and dt.get(k)]
    rd = geo([dt[k] / da[k] for k in ks]) if ks else None
    if rd is None or rd < 0.95:
        ok = False
    why.append(f"decode T {rd and round(rd * 100, 1)} % of A ({dt} vs {da})")
    c = checks()
    fa, ft, ftp = mem_free(c, "W9-A"), mem_free(c, "W9-T"), mem_free(c, "W9-TP-after")
    if ft < 6144:
        ok = False
    why.append(f"node1 free after the runs: A {fa} MB, T {ft} MB, TP after the switches {ftp} MB")
    sw = [r for r in rows(PK) if r.get("label") in ("W9-TP", "W9-TP3") and r.get("round", 0) > 0 and r.get("prompt_tokens")]
    reuse = sum(r.get("reused") or 0 for r in sw) / max(1, sum(r["prompt_tokens"] for r in sw)) if sw else 0.0
    wall = sum(r["wall_s"] for r in sw) / len(sw) if sw else None
    if not sw or reuse < 0.90 or ftp < 4096:
        ok = False
    why.append(f"switches {len(sw)}: reused {reuse * 100:.0f} %, mean wall {wall and round(wall, 1)} s")
    return ok, why


mode = sys.argv[1]
ok, why = pick_ok()
if mode == "pick":
    for w in why:
        print("  " + w)
    print("CAND=pf9-tp.json" if ok else "CAND=none")
else:
    c = checks()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W9-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
