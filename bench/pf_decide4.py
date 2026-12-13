#!/usr/bin/env python3
"""pf_decide4.py - window 4 -> the window 5 candidate (configs/pf-cand5.json).  K1 on if it reads >= 3 % faster than K1
off (same image, FP16); --resident-experts on if its reads are >= 95 % of the K1-on arm's and its decode >= 95 % of
the off arm's (both measured after reads).  Prints the flags; window 5 is the quality gate."""
import json, math, sys
from pathlib import Path
S = Path('/root/strata-ab'); R = S / 'results'
rows = [json.loads(l) for l in (R / 'pf-20261108.jsonl').read_text().splitlines() if l.strip()]
def med(x): x = sorted(x); return x[len(x)//2] if x else None
def geo(v): v = [x for x in v if x]; return math.exp(sum(map(math.log, v)) / len(v)) if len(v) == 3 else None
def pf(label): return geo([med([r['read_tps'] for r in rows if r['label'] == label and r['size'] == s and r.get('read_tps')]) for s in (4096, 16384, 32768)])
def dec(tag):
    p = R / f'{tag}.jsonl'
    if not p.exists(): return None
    rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    v = [med([r['decode_tps'] for r in rs if r.get('mode') == 'decode' and r.get('target') == t and r.get('decode_tps')]) for t in (4096, 'codegen', 'codeedit')]
    return geo(v)
off, on, mem = pf('W4-off'), pf('W4-on'), pf('W4-mem')
doff, dmem = dec('W4-off-dec'), dec('W4-mem-dec')
k1 = bool(off and on and on >= 1.03 * off)
ref = on if k1 else off
resident = bool(mem and ref and mem >= 0.95 * ref and doff and dmem and dmem >= 0.95 * doff)
print(f"prefill geomean: K1 off {off and round(off,1)}, K1 on {on and round(on,1)}, K1+resident {mem and round(mem,1)}; decode off {doff and round(doff,1)}, resident {dmem and round(dmem,1)}")
print(f"K1={'on' if k1 else 'off'} RESIDENT={'on' if resident else 'off'}")
c = json.loads((S / 'configs' / 'pf-nopark-test.json').read_text())
c['env'] = {**c.get('env', {}), 'STRATA_HIP_PROMPT_F16': '1'}
if k1: c['env']['STRATA_GFX906_PATTN'] = '2'   # FP32-level variant (hi/lo q and P, rel err 3.8e-6) for production
if resident: c['args'] = c['args'] + ['--resident-experts']
(S / 'configs' / 'pf-cand5.json').write_text(json.dumps(c, indent=1) + '\n')
