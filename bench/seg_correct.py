#!/usr/bin/env python3
"""Cold-equivalent prompt-read rate of a segmented read (abbench SEG=k) from Strata's engine log.

Strata keeps its prompt-cache checkpoints every 32,768 tokens, so segment k re-reads back to the last checkpoint below
the previous segment's end: the client-side sum of TTFTs (abbench's prefill_tps) counts those re-read tokens twice and
understates the rate. Each segment's engine line gives its own read rate at that depth ("N tokens = R reused + K read
in T ms"); a cold read of the whole prompt takes sum over segments of (new tokens of segment k) / (K_k / T_k).
Usage: seg_correct.py <engine log> <first prompt size of the run> [count of segments, default 5]
Prints, per run found (a run = the segments whose prompt sizes grow from <first size>), raw and corrected rates.
"""
import re
import sys

log, first, nseg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 5
pat = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
rows = [tuple(map(int, m.groups())) for m in map(pat.search, open(log, errors="replace")) if m]
i = 0
while i < len(rows):
    if rows[i][0] == first and i + nseg <= len(rows):
        run = rows[i:i + nseg]
        prev, cold_s, raw_s = 0, 0.0, 0.0
        for n, reused, read, ms in run:
            rate = read / (ms / 1000)
            cold_s += (n - prev) / rate
            raw_s += ms / 1000
            print(f"  segment to {n:>6}: {reused:>6} reused + {read:>6} read in {ms / 1000:7.1f} s ({rate:6.1f} tok/s); "
                  f"new {n - prev:>6}", flush=True)
            prev = n
        print(f"run of {nseg}: {run[-1][0]} tokens, engine read time {raw_s:.1f} s -> raw {run[-1][0] / raw_s:.1f} tok/s; "
              f"cold-equivalent {cold_s:.1f} s -> {run[-1][0] / cold_s:.1f} tok/s")
        i += nseg
    else:
        i += 1
