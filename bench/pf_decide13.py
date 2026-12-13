#!/usr/bin/env python3
"""pf_decide13.py - 2026-11-09 window 13: the sclk ceiling (mi50-guard clock level 4 = today's, 3, 2) at the same 75 W cap.

  pf_decide13.py level   -> a table per level and LEVEL=4|3|2
Per level: cold reads 32k/48k (mean of the two rounds each), decode (medians over both rounds' runs per prompt, geomean
of the three prompts), and from the 1 Hz sampler while a card is busy: mean sclk, share of samples at the floor
(<= 870 MHz), mclk shares, mean and max power, peak junction.  A lower level is taken when its prefill is >= 2 % above
level 4's, its decode >= 97 % of level 4's, its peak junction not more than 1 C above level 4's and its highest sclk
sample confirms the guard applied it; of two that qualify, the higher prefill x decode.
"""
import collections
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
SAMP = S / "logs" / "pf-1109" / "clk-W13.log"
SIZES = (32768, 49152)
TOP = {4: 1425, 3: 1316, 2: 1153}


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


def decode(tag):
    rs = rows(R / f"{tag}.jsonl")
    return {t: med([r["decode_tps"] for r in rs if r.get("mode") == "decode" and r.get("target") == t
                    and r.get("completion_tokens", 0) > 64 and r.get("decode_tps")])
            for t in (4096, "codegen", "codeedit")}


def sampler():
    out = {}
    if not SAMP.exists():
        return out
    lines = SAMP.read_text().splitlines()
    hdr = lines[0].split()
    for l in lines[1:]:
        f = l.split()
        if len(f) != len(hdr) or not f[1].startswith("L"):
            continue
        d = dict(zip(hdr, f))
        for c in ("c0", "c1"):
            try:
                if int(d[c + "_busy"]) >= 95:
                    out.setdefault(f[1], []).append((int(d[c + "_sclk"]), int(d[c + "_mclk"]), int(d[c + "_W"]), int(d[c + "_cap"]),
                                                     int(d[c + "_junc"]), int(d[c + "_edge"])))
            except ValueError:
                pass
    return out


def level():
    sm = sampler()
    base_r, base_d = reads("W13-L4"), decode("W13-L4-dec")
    res = {}
    for L in (4, 3, 2):
        r, d = reads(f"W13-L{L}"), decode(f"W13-L{L}-dec")
        rat = {s: (sum(r[s]) / len(r[s])) / (sum(base_r[s]) / len(base_r[s])) for s in SIZES if s in r and s in base_r}
        p = geo(list(rat.values())) if len(rat) == len(SIZES) else None
        ks = [k for k in base_d if base_d[k] and d.get(k)]
        dd = geo([d[k] / base_d[k] for k in ks]) if ks else None
        b = sm.get(f"L{L}", []) + sm.get(f"L{L}d", [])
        pre = sm.get(f"L{L}", [])
        n = len(pre)
        st = {}
        if n:
            mc = collections.Counter(x[1] for x in pre)
            st = dict(sclk=sum(x[0] for x in pre) / n, floor=100 * sum(1 for x in pre if x[0] <= 870) / n,
                      mclk=", ".join(f"{k}: {100 * v / n:.0f} %" for k, v in sorted(mc.items())),
                      w=sum(x[2] for x in pre) / n, wmax=max(x[2] for x in pre), cap=min(x[3] for x in pre),
                      junc=max(x[4] for x in b), edge=max(x[5] for x in b), top=max(x[0] for x in b))
        res[L] = (p, dd, st, r, d)
        print(f"  level {L} (max {TOP[L]} MHz): prefill {p and round(p * 100, 1)} % of level 4 (" +
              ", ".join(f"{s // 1024}k {' / '.join(f'{x:.0f}' for x in r[s])}" for s in SIZES if s in r) +
              f"); decode {dd and round(dd * 100, 1)} % ({d})")
        if st:
            print(f"      while busy in the reads: sclk mean {st['sclk']:.0f} MHz (highest sample {st['top']}), at the floor {st['floor']:.0f} %; "
                  f"mclk {st['mclk']}; power mean {st['w']:.1f} W, max {st['wmax']} W, lowest cap {st['cap']} W; "
                  f"peak junction {st['junc']} C, edge {st['edge']} C")
    best, best_score = 4, 1.0
    j4 = res[4][2].get("junc", 0)
    for L in (3, 2):
        p, dd, st, _, _ = res[L]
        if not (p and dd and st):
            continue
        applied = st["top"] <= TOP[L] + 40
        ok = p >= 1.02 and dd >= 0.97 and st["junc"] <= j4 + 1 and applied
        print(f"  level {L}: {'qualifies' if ok else 'does not qualify'} (prefill {p:.3f}, decode {dd:.3f}, peak junction {st['junc']} vs {j4} C, "
              f"guard applied it: {'yes' if applied else 'NO'})")
        if ok and p * dd > best_score:
            best, best_score = L, p * dd
    print(f"LEVEL={best}")


if sys.argv[1] == "level":
    level()
