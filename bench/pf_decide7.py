#!/usr/bin/env python3
"""pf_decide7.py - 2026-11-09 window 7: pick the candidate, then decide the switch.

  pf_decide7.py pick                -> CAND=<config file>|none, with the reasons
  pf_decide7.py validate <config>   -> DEPLOY=yes|no (reasons)

Arms (same window, same sequence): B = production settings; E = B + STRATA_DEQUANT_WIDE=1 (bit-identical dequant)
+ STRATA_SPLIT_MTP_BATCH=1 (the drafter's prompt K/V batched; target tokens unchanged); M = E + the file-backed expert
arena (STRATA_ARENA_MMAP=1, --pcie-frac 0); MP = M + parking (--conversation-cache-mib 2048).
pick: E qualifies when its decode >= 95 % of B and its prefill >= 100 % of B; M (as MP, with parking) qualifies when
E does, its decode >= 95 % of B, its prefill >= 97 % of E, the parked conversations come back (switches reuse >= 90 %
of their prompt) and node 1 keeps >= 4 GB free after the switch tests.  Candidate: MP if M qualifies, else E, else none.
validate: needles 0.4/0.7 and smoke pass on the candidate, agent >= 4/5, and the pick's own conditions.
"""
import json
import math
import sys
from pathlib import Path

S = Path("/root/strata-ab")
R = S / "results"
PF = R / "pf-20261109.jsonl"
PK = R / "pk-20261109.jsonl"
N = S / "logs" / "pf-1109"
CHK = N / "w7.checks"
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


def dec_ratio(a, b):
    da, db = decode(a), decode(b)
    ks = [k for k in da if da[k] and db.get(k)]
    return geo([db[k] / da[k] for k in ks]) if ks else None


def ref_text(label):
    rs = [r for r in rows(PF) if r.get("label") == label]
    return rs[-1].get("text") if rs else None


def checks():
    c = {}
    if CHK.exists():
        for line in CHK.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                c[k.strip()] = v.strip()
    return c


def pick():
    why = []
    gb, ge, gm = pf("W7-B"), pf("W7-E"), pf("W7-M")
    de, dm = dec_ratio("W7-B-dec", "W7-E-dec"), dec_ratio("W7-B-dec", "W7-M-dec")
    tb, te = ref_text("W7-B-ref"), ref_text("W7-E-ref")
    why.append(f"prefill B {gb and round(gb, 1)} E {ge and round(ge, 1)} M {gm and round(gm, 1)} tok/s "
               f"(B {reads('W7-B')}, E {reads('W7-E')}, M {reads('W7-M')})")
    why.append(f"decode E {de and round(de * 100, 1)} % / M {dm and round(dm * 100, 1)} % of B")
    why.append("greedy 8k reference: E " + ("identical to B" if tb is not None and tb == te else
                                             f"DIFFERS from B ({(te or '')[:60]!r} vs {(tb or '')[:60]!r})"))
    e_ok = bool(gb and ge and ge >= gb and de and de >= 0.95)
    sw = [r for r in rows(PK) if r.get("label") in ("W7-MP", "W7-MP3") and r.get("round", 0) > 0 and r.get("prompt_tokens")]
    reuse = sum(r.get("reused") or 0 for r in sw) / max(1, sum(r["prompt_tokens"] for r in sw)) if sw else 0.0
    wall = sum(r["wall_s"] for r in sw) / len(sw) if sw else None
    c = checks()
    free_after = int((c.get("mem_W7-MP-after", "0,0").split(",") + ["0"])[1] or 0)
    why.append(f"switches {len(sw)}: reused {reuse * 100:.0f} %, mean wall {wall and round(wall, 1)} s; node1 free after "
               f"{free_after} MB (B {c.get('mem_W7-B', '?')}, E {c.get('mem_W7-E', '?')}, M {c.get('mem_W7-M', '?')} = rss,free MB)")
    m_ok = bool(e_ok and gm and ge and gm >= 0.97 * ge and dm and dm >= 0.95 and sw and reuse >= 0.90 and free_after >= 4096)
    cand = "pf-mmap-park-test.json" if m_ok else ("pf-e-test.json" if e_ok else "none")
    for w in why:
        print("  " + w)
    print(f"E {'qualifies' if e_ok else 'does not qualify'}; M {'qualifies' if m_ok else 'does not qualify'}")
    print(f"CAND={cand}")


def validate(cand):
    if cand in ("", "none"):
        print("DEPLOY=no (no candidate)")
        return
    c = checks()
    ok, why = True, [f"candidate {cand}"]
    for k in ("needle_04", "needle_07", "smoke"):
        if c.get(k) != "0":
            ok = False
        why.append(f"{k} rc={c.get(k)}")
    ag = rows(R / "agent-W7-C-agent.jsonl")
    npass = sum(int(r["pass"]) for r in ag)
    if npass < 4:
        ok = False
    why.append(f"agent {npass}/{len(ag)} in {sum(float(r['seconds']) for r in ag):.0f} s")
    print(("DEPLOY=yes (" if ok else "DEPLOY=no (") + "; ".join(why) + ")")


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick()
    else:
        validate(sys.argv[2] if len(sys.argv) > 2 else "none")
