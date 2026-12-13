#!/usr/bin/env python3
"""pf_decide5.py - window 5 switch rule (same-window baseline): needles PASS, smoke OK, agent >= 4/5, decode geomean
>= 95 % of W5-B, prefill geomean (4k/16k/32k) >= 110 % of W5-B."""
import json, math
from pathlib import Path
R = Path('/root/strata-ab/results'); N = Path('/root/strata-ab/logs/pf-1108')
rows = [json.loads(l) for l in (R / 'pf-20261108.jsonl').read_text().splitlines() if l.strip()]
def med(x): x = sorted(x); return x[len(x)//2] if x else None
def geo(v): v = [x for x in v if x]; return math.exp(sum(map(math.log, v)) / len(v)) if v else None
def pf(label): return {s: med([r['read_tps'] for r in rows if r['label'] == label and r['size'] == s and r.get('read_tps')]) for s in (4096, 16384, 32768)}
def dec(tag):
    p = R / f'{tag}.jsonl'
    rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    return {t: med([r['decode_tps'] for r in rs if r.get('mode') == 'decode' and r.get('target') == t and r.get('decode_tps')]) for t in (4096, 'codegen', 'codeedit')}
chk = dict(l.split('=', 1) for l in (N / 'w5.checks').read_text().split() if '=' in l)
pb, pc = pf('W5-B'), pf('W5-C'); db, dc = dec('W5-B-dec'), dec('W5-C-dec')
gpb, gpc, gdb, gdc = geo(pb.values()), geo(pc.values()), geo(db.values()), geo(dc.values())
ag = [json.loads(l) for l in (R / 'agent-W5-C-agent.jsonl').read_text().splitlines() if l.strip()] if (R / 'agent-W5-C-agent.jsonl').exists() else []
npass = sum(int(r['pass']) for r in ag)
print(f"prefill B {pb} C {pc}\ndecode  B {db} C {dc}")
ok, why = True, []
for k in ('needle_04', 'needle_07', 'smoke'):
    if chk.get(k) != '0': ok = False; why.append(f'{k}={chk.get(k)}')
if npass < 4: ok = False
why.append(f'agent {npass}/{len(ag)} in {sum(float(r["seconds"]) for r in ag):.0f} s')
rd = gdc / gdb if gdb and gdc else None
if rd is None or rd < 0.95: ok = False
why.append(f'decode {rd and round(rd * 100, 1)} % of B')
rp = gpc / gpb if gpb and gpc else None
if rp is None or rp < 1.10: ok = False
why.append(f'prefill {rp and round(rp * 100, 1)} % of B ({gpc and round(gpc)} vs {gpb and round(gpb)} tok/s)')
print(('DEPLOY=yes (' if ok else 'DEPLOY=no (') + '; '.join(why) + ')')
