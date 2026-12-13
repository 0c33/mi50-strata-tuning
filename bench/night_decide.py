#!/usr/bin/env python3
"""night_decide.py - the table and the go/no-go for morning_upgrade.sh (2026-11-07 night prep).

  night_decide.py <results dir> <A tag> <B tag> <C tag> [<V tag>] [--checks FILE]

A = production engine + production config (baseline), B = new engine with the same arguments (pure engine A/B),
C = new engine + agent cache config (validated: smoke, needles, agent, decode), V = C + vision (optional).
--checks FILE: key=value lines written by the shell script (smoke_C=0, needle_C_04=0, vision_V=PASS, ...).
Prints the table and, on the last line, DECISION=<switch-vision|switch-text|keep> with the reason.
"""
import json
import math
import sys
from pathlib import Path

R = Path(sys.argv[1])
tags = [a for a in sys.argv[2:] if not a.startswith("--")]
A, B, C = tags[:3]
V = tags[3] if len(tags) > 3 else None
checks = {}
if "--checks" in sys.argv:
    for line in Path(sys.argv[sys.argv.index("--checks") + 1]).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            checks[k.strip()] = v.strip()


def rows(tag):
    p = R / f"{tag}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def decode(tag):
    out = {}
    for t in (4096, "codegen", "codeedit"):
        v = [r["decode_tps"] for r in rows(tag)
             if r.get("mode") == "decode" and r.get("target") == t and r.get("completion_tokens", 0) > 64 and r.get("decode_tps")]
        out[t] = med(v)
    return out


def prefill(tag):
    out = {}
    for t in (4096, 32768):
        v = [r["prefill_tps"] for r in rows(tag) if r.get("mode") == "prefill" and r.get("target") == t and r.get("prefill_tps")]
        out[t] = med(v)
    return out


def agent(tag):
    p = R / f"agent-{tag}.jsonl"
    if not p.exists():
        return None
    rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return sum(int(r["pass"]) for r in rs), len(rs), sum(float(r["seconds"]) for r in rs)


def geo(d):
    v = [x for x in d.values() if x]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def f(x, w=7):
    return f"{x:{w}.1f}" if isinstance(x, (int, float)) and x is not None else f"{'-':>{w}}"


arms = [(A, "A prod engine 0.1.47"), (B, "B 0.1.58 same args"), (C, "C 0.1.58 + agent cache")] + ([(V, "V C + vision")] if V else [])
print(f"{'arm':28} {'prose4k':>7} {'codegen':>7} {'codeedit':>8} {'pf 4k':>7} {'pf 32k':>7}  agent")
data = {}
for tag, name in arms:
    d, p, a = decode(tag), prefill(tag), agent(tag)
    data[tag] = (d, p, a)
    ag = f"{a[0]}/{a[1]} in {a[2]:.0f} s" if a else "-"
    print(f"{name:28} {f(d[4096])} {f(d['codegen'])} {f(d['codeedit'], 8)} {f(p[4096])} {f(p[32768])}  {ag}")

dA, pA, aA = data[A]
dB, pB, _ = data[B]
dC, pC, aC = data[C]
reasons = []
r_dec = geo(dB) / geo(dA) if geo(dA) and geo(dB) else None
r_pf = geo(pB) / geo(pA) if geo(pA) and geo(pB) else None
print(f"\nB/A decode {f(r_dec and r_dec * 100, 5)} %   B/A prefill {f(r_pf and r_pf * 100, 5)} %")
ok = True
for k in ("smoke_C", "needle_C_04", "needle_C_07"):
    if checks.get(k) != "0":
        ok = False
        reasons.append(f"{k} rc={checks.get(k)}")
if aC is None or aC[0] < max(4, (aA[0] if aA else 5) - 1):
    ok = False
    reasons.append(f"agent C {aC}")
if r_dec is None or r_dec < 0.97:
    ok = False
    reasons.append(f"decode ratio {r_dec}")
if r_pf is None or r_pf < 0.95:
    ok = False
    reasons.append(f"prefill ratio {r_pf}")
if not ok:
    print("DECISION=keep (" + "; ".join(reasons) + ")")
    sys.exit(0)
if V:
    dV = data[V][0]
    r_vis = geo(dV) / geo(dC) if geo(dV) and geo(dC) else None
    print(f"V/C decode {f(r_vis and r_vis * 100, 5)} %   vision probe {checks.get('vision_V')}   smoke V rc={checks.get('smoke_V')}")
    if checks.get("vision_V") == "PASS" and checks.get("smoke_V") == "0" and r_vis and r_vis >= 0.95:
        print("DECISION=switch-vision (C validated; vision probe passed; decode cost "
              f"{(1 - r_vis) * 100:.1f} %)")
        sys.exit(0)
    reasons.append(f"vision not taken (probe {checks.get('vision_V')}, smoke {checks.get('smoke_V')}, ratio {r_vis})")
print("DECISION=switch-text (C validated" + ("; " + "; ".join(reasons) if reasons else "") + ")")
