#!/usr/bin/env python3
"""One line per case for lab/strata/bench.py run dirs: decode tok/s, engine ms/window, tok/window, on-path share.

Usage: benchsum.py RUN_DIR [RUN_DIR ...]   (run dirs under /root/gfx-build/strata-scratch/bench/)
The k-th 'strata decode timing' / 'strata pipeline:' line of the run's engine log belongs to the k-th request.
"""
import json, re, sys
from pathlib import Path

DT = re.compile(r'^strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window'
                r'.*?GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+)')
PL = re.compile(r'^strata pipeline: (\d+) windows in \d+ ms .*?: (\d+) speculative, (\d+) on the path, (\d+) rolled back')


def engine_lines(run):
    for name in ('engine.log', 'server.log'):
        p = run / name
        if p.exists():
            txt = p.read_text(errors='replace').splitlines()
            if any(l.startswith('strata decode timing') for l in txt):
                return txt
    return []


def main():
    for arg in sys.argv[1:]:
        run = Path(arg)
        rows = [json.loads(l) for l in (run / 'results.jsonl').read_text().splitlines() if l.strip()]
        cases = [r for r in rows if 'case' in r]
        lines = engine_lines(run)
        dts = [m for m in (DT.match(l) for l in lines) if m]
        pls = [m for m in (PL.match(l) for l in lines) if m]
        print(f'== {run.name}')
        for i, c in enumerate(cases):
            e = c.get('engine', {})
            acc = e.get('draft_n_accepted', 0) / max(e.get('draft_n', 0), 1)
            s = (f"  {c['case']:7s} ctx {c['prompt_tokens']:6d}  ttft {c['ttft_s']:6.1f}s  pf {c['prefill_tok_s']:7.1f}"
                 f"  dec {c['decode_tok_s']:5.1f}  acc {acc:.2f}")
            if i < len(dts):
                d = dts[i]
                s += f"  | {float(d.group(4)):5.1f} ms/w {float(d.group(3)):4.2f} t/w gpu {float(d.group(5)):5.1f} host {float(d.group(6)):4.1f}"
            if i < len(pls):
                p = pls[i]
                s += f"  on {int(p.group(3)) / max(int(p.group(1)), 1):.0%}"
            print(s)


if __name__ == '__main__':
    main()
