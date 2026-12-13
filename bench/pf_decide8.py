#!/usr/bin/env python3
"""pf_decide8.py - 2026-11-09 window 8: greedy forward selection of the k5 image's changes.

  pf_decide8.py step <base-tag> <base-cfg> <arm-tag> <arm-cfg>  -> "<tag> <cfg>" of the one to build on next
  pf_decide8.py pick <chain-tag> <chain-cfg>                     -> CAND=<cfg> CTAG=<tag>, or CAND=none
  pf_decide8.py validate <cfg>                                   -> DEPLOY=yes|no (reasons)
step: the arm is kept when its 32k+48k geomean is >= 101 % of the base's, its 16k read >= 97 % of the base's, and its
8k greedy reference (reasoning + answer, first 150 characters) equals P's.  pick: the chain's end must read >= 103 % of
P on the 32k+48k geomean.  validate: needles + smoke pass, agent >= 4/5, decode >= 95 % of P.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
CHK = S / "logs" / "pf-1109" / "w8.checks"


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


def long_geo(label):
    d = reads(label)
    return geo([d.get(32768), d.get(49152)]) if d.get(32768) and d.get(49152) else None


def ref(label, n=150):
    # the greedy 96-token reference: its reasoning and answer text (a thinking model puts all 96 tokens in the reasoning).
    # Only the first n characters count: batch-shaped rounding (draft-dependent verify windows) can flip a near-tie later
    rs = [r for r in rows(PF) if r.get("label") == label + "-ref"]
    if not rs:
        return None
    t = (rs[-1].get("reasoning") or "") + "|" + (rs[-1].get("text") or "")
    return t[:n] if len(t) > 8 else None


def decode(tag):
    rs = rows(R / f"{tag}.jsonl")
    return {t: med([r["decode_tps"] for r in rs if r.get("mode") == "decode" and r.get("target") == t
                    and r.get("completion_tokens", 0) > 64 and r.get("decode_tps")])
            for t in (4096, "codegen", "codeedit")}


mode = sys.argv[1]
if mode == "step":
    btag, bcfg, atag, acfg = sys.argv[2:6]
    b, a = long_geo(btag), long_geo(atag)
    b16, a16 = reads(btag).get(16384), reads(atag).get(16384)
    same = ref(atag) is not None and ref(atag) == ref("W8-P")
    keep = bool(a and b and a >= 1.01 * b and a16 and b16 and a16 >= 0.97 * b16 and same)
    sys.stderr.write(f"step {atag}: long {a and round(a, 1)} vs base {btag} {b and round(b, 1)}; 16k {a16} vs {b16}; "
                     f"ref {'same' if same else 'DIFFERS'} -> {'keep' if keep else 'drop'}\n")
    print(f"{atag} {acfg}" if keep else f"{btag} {bcfg}")
elif mode == "pick":
    ctag, ccfg = sys.argv[2], sys.argv[3]
    p, c = long_geo("W8-P"), long_geo(ctag)
    for tag in ("W8-P", "W8-g", "W8-g8", "W8-g4", "W8-gt", "W8-gh", "W8-gs", "W8-ga"):
        d = reads(tag)
        if d:
            g = long_geo(tag)
            print(f"  {tag:6s} {d} long-geomean {g and round(g, 1)} ({g and p and round(g / p * 100, 1)} % of P); ref "
                  f"{'same' if ref(tag) == ref('W8-P') else 'DIFFERS'}")
    if ctag != "W8-P" and p and c and c >= 1.03 * p:
        print(f"CAND={ccfg}\nCTAG={ctag}")
    else:
        print("CAND=none")
elif mode == "validate":
    cand = sys.argv[2] if len(sys.argv) > 2 else "none"
    if cand == "none":
        print("DEPLOY=no (no candidate)"); sys.exit(0)
    chk = {}
    if CHK.exists():
        for line in CHK.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1); chk[k.strip()] = v.strip()
    ok, why = True, [f"candidate {cand}"]
    for k in ("needle_04", "needle_07", "smoke"):
        if chk.get(k) != "0":
            ok = False
        why.append(f"{k} rc={chk.get(k)}")
    ag = rows(R / "agent-W8-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    da, db = decode("W8-P-dec"), decode("W8-C-dec")
    ks = [k for k in da if da[k] and db.get(k)]
    rd = geo([db[k] / da[k] for k in ks]) if ks else None
    if rd is None or rd < 0.95:
        ok = False
    why.append(f"decode {rd and round(rd * 100, 1)} % of P ({db} vs {da})")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
