#!/usr/bin/env python3
"""pf_decide14.py - 2026-11-10 window 14: the layer split for prompts.  STRATA_PREFILL_TIMING on prod6 (split 27): card 0's
27 layers take 58.1 s of a 32k read, card 1's 21 layers 43.6 s, so card 1 waits a quarter of the time.  Arms S27 (as
production, parking off), S25, S24: the same image and switches, another "layer_split" and the trim counts that fit it.

  pf_decide14.py pick              -> CAND=pf14-s25.json | pf14-s24.json | none
  pf_decide14.py parking <cand>    -> PARKING=ok | no
  pf_decide14.py validate <cand>   -> DEPLOY=yes|no
An arm qualifies with: prefill geomean over 4k/16k/32k/48k (mean of its 2 rounds / S27's) >= 1.04, no size < 0.97,
decode (second round, medians of 3 per prompt, geomean) >= 97 % of S27's, >= 6 GB of node 1 free after its runs.  Of two
that qualify: the higher prefill x decode.  parking: >= 90 % of the switched prompts reused, >= 3 GB free after.
validate: the arm's rule + parking + needles 0.4 / 0.7 + smoke + agent >= 4/5.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261110.jsonl"
PK = R / "pk-20261110.jsonl"
CHK = S / "logs" / "pf-1110" / "w14.checks"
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
    return by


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
    b, a = reads("W14-S27"), reads(f"W14-{name}")
    if not a:
        return False, 0.0, 0.0, f"{name}: not run"
    rat = {s: (sum(a[s]) / len(a[s])) / (sum(b[s]) / len(b[s])) for s in SIZES if s in a and s in b}
    g = geo(list(rat.values())) if len(rat) == len(SIZES) else None
    dp, da = decode("W14-S27-dec"), decode(f"W14-{name}-dec")
    ks = [k for k in dp if dp[k] and da.get(k)]
    d = geo([da[k] / dp[k] for k in ks]) if ks else None
    fr = free(f"W14-{name}-r2")
    ok = bool(g and g >= 1.04 and min(rat.values()) >= 0.97 and d and d >= 0.97 and fr >= 6144)
    txt = (f"{name}: prefill {g and round(g * 100, 1)} % of S27 (" +
           ", ".join(f"{s // 1024}k {' / '.join(f'{x:.0f}' for x in a[s])} vs {' / '.join(f'{x:.0f}' for x in b[s])}" for s in SIZES if s in rat) +
           f"); decode {d and round(d * 100, 1)} % ({ {k: v and round(v, 1) for k, v in da.items()} } vs { {k: v and round(v, 1) for k, v in dp.items()} });"
           f" node1 free after its runs {fr} MB (S27 {free('W14-S27-r2')} MB) -> " + ("qualifies" if ok else "does not qualify"))
    return ok, g or 0.0, d or 0.0, txt


def pick():
    best, score = "none", 0.0
    for name in ("S25", "S24"):
        ok, g, d, txt = arm(name)
        print("  " + txt)
        if ok and g * d > score:
            best, score = f"pf14-{name.lower()}.json", g * d
    print("CAND=" + best)


def parking():
    sw = [r for r in rows(PK) if r.get("label") in ("W14-CP", "W14-CP3") and r.get("round", 0) > 0 and r.get("prompt_tokens")]
    reuse = sum(r.get("reused") or 0 for r in sw) / max(1, sum(r["prompt_tokens"] for r in sw)) if sw else 0.0
    wall = sum(r["wall_s"] for r in sw) / len(sw) if sw else None
    fr = free("W14-CP-after")
    ok = bool(sw) and reuse >= 0.90 and fr >= 3072
    print(f"  parking: {len(sw)} switches, reused {reuse * 100:.0f} %, mean wall {wall and round(wall, 1)} s, node1 free after {fr} MB")
    return ok


def garm():
    b, a = reads("W14-P8"), reads("W14-G")
    rat = {s: (sum(a[s]) / len(a[s])) / (sum(b[s]) / len(b[s])) for s in SIZES if s in a and s in b}
    g = geo(list(rat.values())) if len(rat) == len(SIZES) else None
    dp, da = decode("W14-P8-dec"), decode("W14-G-dec")
    ks = [k for k in dp if dp[k] and da.get(k)]
    d = geo([da[k] / dp[k] for k in ks]) if ks else None
    ok = bool(g and g >= 1.03 and min(rat.values()) >= 0.97 and d and d >= 0.97)
    tb = [r for r in rows(PF) if r.get("label") == "W14-P8-ref"]
    tc = [r for r in rows(PF) if r.get("label") == "W14-G-ref"]
    same = ""
    if tb and tc:
        x = (tb[-1].get("reasoning") or "") + "|" + (tb[-1].get("text") or "")
        y = (tc[-1].get("reasoning") or "") + "|" + (tc[-1].get("text") or "")
        n = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
        same = f"; greedy 8k reference identical for the first {n} of {len(x)} characters"
    txt = (f"G: prefill {g and round(g * 100, 1)} % of P8 (" +
           ", ".join(f"{s // 1024}k {' / '.join(f'{x:.0f}' for x in a[s])} vs {' / '.join(f'{x:.0f}' for x in b[s])}" for s in SIZES if s in rat) +
           f"); decode {d and round(d * 100, 1)} % ({ {k: v and round(v, 1) for k, v in da.items()} } vs { {k: v and round(v, 1) for k, v in dp.items()} })"
           + same + " -> " + ("qualifies" if ok else "does not qualify"))
    return ok, txt


mode = sys.argv[1]
if mode == "gpick":
    ok, txt = garm()
    print("  " + txt)
    print("GCAND=" + ("yes" if ok else "no"))
elif mode == "gvalidate":
    ok, txt = garm()
    why = [txt]
    c = {}
    p = Path(str(CHK) + ".g")
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                c[k.strip()] = v.strip()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W14-G-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("GDEPLOY=yes (" if ok else "GDEPLOY=no (") + "; ".join(why) + ")")
elif mode == "pick":
    pick()
elif mode == "parking":
    print("PARKING=" + ("ok" if parking() else "no"))
else:
    cand = sys.argv[2] if len(sys.argv) > 2 else "none"
    if cand == "none":
        print("DEPLOY=no (no candidate)")
        sys.exit(0)
    name = "S25" if "s25" in cand else "S24"
    ok, g, d, txt = arm(name)
    why = [txt]
    pk = parking()
    ok = ok and pk
    why.append("parking " + ("ok" if pk else "NOT ok"))
    c = checks()
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W14-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
