#!/usr/bin/env python3
"""Real-traffic decode/prefill speed per engine run, from Strata's cumulative engine log.

Usage: prodlog.py LOG [--min-req N] [--runs] [--detail START_PREFIX ...]
A run starts at an "engine started" line. A request is one "strata serve: prompt N tokens = ..." line.
Decode tok/s per bucket = sum(generated) / sum(decode ms) over requests with >= MIN_GEN generated tokens.
"""
import re, sys, statistics as st

MIN_GEN = 64
START = re.compile(r'^\[strata\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) engine started')
REQ = re.compile(r'^strata serve: prompt (\d+) tokens = (\d+) reused \+ (?:(\d+) of )?(\d+) read in (\d+) ms'
                 r'.*?, (\d+) generated in (\d+) ms')
BUCKETS = [(0, 16384, '<16k'), (16384, 65536, '16-64k'), (65536, 131072, '64-128k'), (131072, 10**9, '>=128k')]


def parse(path):
    runs, cur = [], None
    with open(path, errors='replace') as fh:
        for line in fh:
            m = START.match(line)
            if m:
                cur = {'start': m.group(1), 'req': [], 'args': line}
                runs.append(cur)
                continue
            if cur is None:
                continue
            m = REQ.match(line)
            if m:
                ctx, reused, _, read, read_ms, gen, gen_ms = (int(x) if x else 0 for x in m.groups())
                cur['req'].append((ctx, reused, read, read_ms, gen, gen_ms))
    return runs


def bucket(ctx):
    for lo, hi, name in BUCKETS:
        if lo <= ctx < hi:
            return name


def summarize(reqs):
    out = {}
    for _, _, name in BUCKETS:
        rs = [r for r in reqs if bucket(r[0]) == name and r[4] >= MIN_GEN and r[5] > 0]
        g = sum(r[4] for r in rs); ms = sum(r[5] for r in rs)
        med = st.median([r[4] * 1000.0 / r[5] for r in rs]) if rs else 0
        pf = [r for r in reqs if bucket(r[0]) == name and r[2] >= 2048 and r[3] > 0]
        pg = sum(r[2] for r in pf); pms = sum(r[3] for r in pf)
        out[name] = (len(rs), g, (g * 1000.0 / ms) if ms else 0, med, len(pf), (pg * 1000.0 / pms) if pms else 0)
    return out


def main():
    a = sys.argv[1:]
    path = a[0]
    min_req = int(a[a.index('--min-req') + 1]) if '--min-req' in a else 20
    runs = parse(path)
    if '--runs' in a:
        for i, r in enumerate(runs):
            if len(r['req']) >= min_req:
                gen = sum(x[4] for x in r['req'])
                print(f"{i:3d} {r['start']} req={len(r['req']):5d} gen={gen:8d}")
        return
    if '--detail' in a:
        groups = a[a.index('--detail') + 1:]
        for gspec in groups:
            lo, hi = gspec.split('..')  # start-time prefixes, inclusive range of runs
            sel = [r for r in runs if lo <= r['start'][:len(lo)] and r['start'][:len(hi)] <= hi]
            reqs = [x for r in sel for x in r['req']]
            s = summarize(reqs)
            print(f"== runs {lo} .. {hi}: {len(sel)} runs, {len(reqs)} requests")
            print(f"   {'bucket':8s} {'n':>5s} {'gen tok':>9s} {'decode t/s':>10s} {'median':>7s} | {'reads':>5s} {'prefill t/s':>11s}")
            for _, _, name in BUCKETS:
                n, g, agg, med, npf, pf = s[name]
                print(f"   {name:8s} {n:5d} {g:9d} {agg:10.1f} {med:7.1f} | {npf:5d} {pf:11.1f}")


if __name__ == '__main__':
    main()
