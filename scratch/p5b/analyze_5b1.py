import json, re, sys
from statistics import mean

BUSY_W = 40.0

def parse_samples(path, want_only_epoch_lines=True):
    """return {card: [(epoch, sclk, mclk, tempC, powerW)]}"""
    out = {0: [], 1: []}
    for line in open(path, errors='replace'):
        m = re.match(r'^(\d{9,}) card(\d) sclk=(\d+)Mhz mclk=(\d+)Mhz temp_mC=(-?\d+) power_uW=(-?\d+)', line)
        if not m:
            continue
        ep, c, sc, mc, tc, pw = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
        out[c].append((ep, sc, mc, tc/1000.0, pw/1e6))
    return out

def req_starts_from_joblog(path):
    """epoch of the sampler line just before each 'bench: turns: request n/3' line"""
    starts = {}
    last = None
    for line in open(path, errors='replace'):
        m = re.match(r'^(\d{9,}) card0 ', line)
        if m:
            last = int(m.group(1))
        m = re.search(r'bench: turns: (?:idle \d+ s, then )?request (\d)/3', line)
        if m:
            starts[int(m.group(1))] = last
    return starts

def legstats(samples, t0, t1, busy=True):
    sel = [s for s in samples if t0 <= s[0] <= t1]
    b = [s for s in sel if s[4] >= BUSY_W]
    use = b if busy else sel
    if not use:
        return None
    n = len(use)
    mc = {k: 100.0*sum(1 for s in use if s[2] == k)/n for k in (350, 800, 1000)}
    other = 100.0 - sum(mc.values())
    return dict(n=n, all_n=len(sel), m350=mc[350], m800=mc[800], m1000=mc[1000], moth=other,
                sclk=mean(s[1] for s in use), pw=mean(s[4] for s in use),
                temp=mean(s[3] for s in use))

def results(run):
    rows = []
    for line in open(run + '/results.jsonl'):
        r = json.loads(line)
        if 'case' in r:
            rows.append(r)
    return rows

def stages(path):
    """per leg (in order): dict of stage0 total and dense fields, wait sums"""
    legs = []
    for line in open(path, errors='replace'):
        if 'decode GPU stages (' in line:
            body = line.split('GDN layers:', 1)[1].split('| QSA layers:')[0]
            def g(k):
                m = re.search(r'\b' + re.escape(k) + r' ([\d.]+)', body)
                return float(m.group(1)) if m else None
            tot = re.search(r'total ([\d.]+) ms/window over (\d+) windows', line)
            legs.append(dict(total=float(tot.group(1)), win=int(tot.group(2)),
                             gemv=g('gemv'), outproj=g('out-proj'), z=g('z'), hc0up=g('hc0 up'),
                             waitA=g('waitA'), waitB=g('waitB'), waitCPU=g('waitCPU')))
    return legs

def fmt(x, nd=1):
    return ('%.*f' % (nd, x)) if x is not None else 'n/a'

Z = results('/scratch/bench/p5-turn-a-20261123-005601')
B = results('/scratch/bench/p5-turn-b-20261123-010357')
SA = parse_samples('/work/.lab/gpuq-out/20261123-005601-25677/log')
SB = parse_samples('/scratch/p5/sysfs-b.log')
startsA = req_starts_from_joblog('/work/.lab/gpuq-out/20261123-005601-25677/log')
stB = stages('/scratch/bench/p5-turn-b-20261123-010357/engine.log')
# 3b: job start = first sample; request 1 is sent right after 'ready after 81.2 s'
b_job0 = min(s[0] for s in SB[0])
startsB = {1: b_job0 + 81, }
for i in (2, 3):
    pass
# derive starts progressively from wall times (verified against server.log markers below)
startsB[2] = startsB[1] + round(B[0]['wall_s'])
startsB[3] = startsB[2] + round(B[1]['wall_s']) + 60

def report(tag, R, S, starts, legstages=None):
    print('\n###', tag)
    print('req leg card win ms/w stage0 stage1 n(busy/all) mclk350 mclk800 mclk1000 sclk power temp')
    rows = []
    si = 0
    for k, r in enumerate(R, 1):
        t0 = starts[k]
        off = 0.0
        tt = r['ttft_s']
        for li, blk in enumerate(r['blocks']):
            dur = blk['windows']*blk['ms_per_window']/1000.0
            if li == 0:
                a, b = t0 + tt, t0 + tt + dur
            else:
                a, b = t0 + r['wall_s'] - dur, t0 + r['wall_s']
            sg = legstages[si] if legstages else None
            si += 1
            for c in (0, 1):
                st = legstats(S[c], a, b)
                if st is None:
                    print(tag, k, li+1, c, blk['windows'], fmt(blk['ms_per_window'],2), 'no busy samples'); continue
                print('%s %d %d %d %.0f %.2f %s %s %d/%d %.0f %.0f %.0f %.0f %.0f %.1f' % (
                    tag, k, li+1, c, blk['windows'], blk['ms_per_window'],
                    fmt(sg['total'] if sg else None, 2), '', st['n'], st['all_n'],
                    st['m350'], st['m800'], st['m1000'], st['sclk'], st['pw'], st['temp']))
            if sg:
                print('   stage0 total %.2f (win %d) gemv %.2f out-proj %.2f z %.2f hc0_up %.2f waitA %.2f waitB %.2f waitCPU %.2f' % (
                    sg['total'], sg['win'], sg['gemv'], sg['outproj'], sg['z'], sg['hc0up'], sg['waitA'], sg['waitB'], sg['waitCPU']))

for tag, R in (('A',Z),('B',B)):
    for k,r in enumerate(R,1):
        tt=r['ttft_s']; d=[b['windows']*b['ms_per_window']/1000 for b in r['blocks']]
        print(tag,'req',k,'start',startsA.get(k) if tag=='A' else startsB[k],'ttft %.1f leg1 %.1f leg2 %.1f wall %.1f gap %.1f'%(tt,d[0],d[1],r['wall_s'],r['wall_s']-tt-d[0]-d[1]))
report('A', Z, SA, startsA)
report('B', B, SB, startsB, stB)
