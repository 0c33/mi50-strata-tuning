#!/usr/bin/env python3
"""pf_decide2.py - 2026-11-08 prefill window 2: pick the candidate, then decide the switch.

  pf_decide2.py pick                 -> writes configs/pf-cand.json, prints CAND=... lines
  pf_decide2.py validate <tag>       -> prints DEPLOY=yes|no (reasons); needs the window's .checks file

pick: best (split, pipe) by the geomean of cold read tok/s over 4k/16k/32k among the W2-A (split 27) and W2-B (split 24)
reads, all with FP16 prompt GEMMs.  Split 24 is only eligible when P3's decode (bf16, the same decode path) is >= 97 %
of arm C's (today's production engine).  A screen (W2-C-*) joins the candidate when its 16k read is >= 5 % faster than
W2-A's default-pipe 16k read on the same boot settings.
validate: the user's rule - needles PASS, smoke OK, agent >= 4/5, decode >= 97 % of arm C, prefill >= 110 % of today's
production prompt path (P1-base: split 27, bf16, default chunks).
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261108.jsonl"
C_ARM = "U-C-0212agent-20261108-1808"
SIZES = (4096, 16384, 32768)


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def geo(v):
    v = [x for x in v if x]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def decode(tag):
    rs = rows(R / f"{tag}.jsonl")
    out = {}
    for t in (4096, "codegen", "codeedit"):
        out[t] = med([r["decode_tps"] for r in rs if r.get("mode") == "decode" and r.get("target") == t
                      and r.get("completion_tokens", 0) > 64 and r.get("decode_tps")])
    return out


def reads(label, pipe):
    by = {}
    for r in rows(PF):
        if r.get("label") == label and str(r.get("pipe")) == str(pipe) and r.get("read_tps") and r.get("reused", 1) < 64:
            by.setdefault(r["size"], []).append(r["read_tps"])
    return {s: med(v) for s, v in by.items()}


def pf_geo(label, pipe):
    d = reads(label, pipe)
    if label == "W2-A" and pipe == "default":
        # W2-A's default-pipe 32k read was lost to the parking-hang restart (21:40); P2-f16 ran the same settings
        # (split 27, FP16 prompt GEMMs, PREFILL_TIMING, default pipe) an hour earlier: fill only what is missing
        for s_, v in reads("P2-f16", "default").items():
            d.setdefault(s_, v)
    return geo([d.get(s) for s in SIZES]) if all(d.get(s) for s in SIZES) else None


def dec_ratio(tag):
    a, b = decode(C_ARM), decode(tag)
    ks = [k for k in a if a[k] and b.get(k)]
    return geo([b[k] / a[k] for k in ks]) if ks else None


mode = sys.argv[1]
if mode == "dec24":
    r24 = dec_ratio("P3-split24-dec")
    print(f"split 24 decode vs arm C: {r24 and round(r24 * 100, 1)} %  {decode('P3-split24-dec')} vs {decode(C_ARM)}")
    sys.exit(0 if r24 is not None and r24 >= 0.97 else 1)
if mode == "pick":
    base = pf_geo("P1-base", "default")
    print(f"today's production prompt path (P1-base) geomean {base and round(base, 1)} tok/s")
    r24 = dec_ratio("P3-split24-dec")
    ok24 = r24 is not None and r24 >= 0.97
    print(f"split 24 decode vs arm C: {r24 and round(r24 * 100, 1)} % -> {'eligible' if ok24 else 'NOT eligible'}")
    best = None
    for split, label in (("27", "W2-A"), ("24", "W2-B")):
        if split == "24" and not ok24:
            continue
        for pipe in ("default", "512", "1024"):
            g = pf_geo(label, pipe)
            print(f"  split {split} pipe {pipe:>7}: {g and round(g, 1)} tok/s  {reads(label, pipe)}")
            if g and (best is None or g > best[0]):
                best = (g, split, pipe)
    if best is None:
        print("CAND=none")
        sys.exit(1)
    g, split, pipe = best
    env = {"STRATA_HIP_PROMPT_F16": "1"}
    a16 = reads("W2-A", "default").get(16384)
    for label, var, val in (("W2-C-dmmq", "STRATA_DENSE_MMQ", "1"),):
        s16 = reads(label, "default").get(16384)
        take = bool(a16 and s16 and s16 >= 1.05 * a16)
        print(f"  screen {var}={val}: 16k {s16} vs {a16} -> {'TAKEN' if take else 'not taken'}")
        if take:
            env[var] = val
    cfg = json.loads((S / "configs" / ("pf-split24.json" if split == "24" else "n0212-agent.json")).read_text())
    cfg["env"] = {**cfg.get("env", {}), **env}
    if pipe != "default":
        cfg["args"] = cfg["args"] + ["--prefill-pipe", str(int(float(pipe)))]
    # 2026-11-08 W2-A: a park past ~1 GB stalled 60 s in NUMA-node-1 reclaim (node 1 had 244 MB free) and the engine
    # watchdog restarted the engine; the engine's RAM floor reads the host's MemAvailable inside Docker, so it cannot
    # see that.  Until the floor is NUMA-aware: a 1 GiB budget (3 parks / 985 MB ran cleanly).
    a = cfg["args"]
    if "--conversation-cache-mib" in a:
        a[a.index("--conversation-cache-mib") + 1] = "1024"
    (S / "configs" / "pf-cand.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"CAND=split{split} pipe={pipe} env={env} geomean={g:.1f} tok/s ({g / base * 100:.0f} % of today)" if base else f"CAND={best}")
    print(f"CAND_PF={g:.2f}")
    print(f"BASE_PF={base:.2f}" if base else "BASE_PF=0")
elif mode == "validate":
    tag = sys.argv[2]
    chk = {}
    for line in (S / "logs" / "pf-1108" / "w2.checks").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            chk[k.strip()] = v.strip()
    why, ok = [], True
    for k in ("needle_04", "needle_07", "smoke"):
        if chk.get(k) != "0":
            ok = False
            why.append(f"{k} rc={chk.get(k)}")
    ag = rows(R / f"agent-{tag}.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    rd = dec_ratio(tag)
    if rd is None or rd < 0.97:
        ok = False
    why.append(f"decode {rd and round(rd * 100, 1)} % of arm C ({decode(tag)})")
    cand, base = float(chk.get("cand_pf", 0)), float(chk.get("base_pf", 0))
    if not (cand and base and cand >= 1.10 * base):
        ok = False
    why.append(f"prefill {cand:.0f} vs {base:.0f} tok/s ({cand / base * 100 if base else 0:.0f} %)")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")
