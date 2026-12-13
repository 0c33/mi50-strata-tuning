#!/usr/bin/env python3
"""Part 6 step 1+3: per-leg windows/deciles from the pipeline trace, CPU ms per leg, engine counters."""
import json, sys
from statistics import mean

BASE = sys.argv[1] if len(sys.argv) > 1 else "/scratch/p6"
LEGS = [json.loads(l) for l in open(BASE + "/legs.jsonl")]
TRACE = BASE + "/trace-legs.txt"


def load_trace(path):
    reqs, cur = [], None
    for ln in open(path, errors="replace"):
        if ln.startswith("# request"):
            cur = []
            reqs.append(cur)
            continue
        p = ln.split()
        if len(p) == 5 and cur is not None:
            cur.append((float(p[0]), p[1], int(p[2]), int(p[3]), int(p[4])))
    return reqs


def windows(events):
    V = [e for e in events if e[1] == "V"]
    out, prev = [], None
    first = next((e[0] for e in events if e[1] == "L0" and e[4] < 10), V[0][0] if V else 0.0)
    for t, ev, seq, a, flag in V:
        out.append({"t": t, "dt": t - (first if prev is None else prev), "tok": a + 1,
                    "on": 1 if flag == 1 else 0})
        prev = t
    return out


def deciles(ws):
    n, rows = len(ws), []
    for d in range(10):
        s = ws[n * d // 10: n * (d + 1) // 10]
        if not s:
            continue
        on = [w["dt"] for w in s if w["on"]]
        fr = [w["dt"] for w in s if not w["on"]]
        rows.append((d, len(s), mean(w["dt"] for w in s), len(on) / len(s),
                     mean(on) if on else None, mean(fr) if fr else None,
                     mean(w["tok"] for w in s)))
    return rows


def f(v, w=6, p=1):
    return f"{v:{w}.{p}f}" if isinstance(v, float) else f"{v:>{w}}"


def main():
    reqs = load_trace(TRACE)
    pl = [i for i, r in enumerate(LEGS) if any(b.get("dt_windows") and "on_path" in b for b in r["blocks"])]
    print(f"trace {len(reqs)} sections {[len(r) for r in reqs]}; pipelined: {[LEGS[i]['leg'] for i in pl]}")
    k = 0
    for i, row in enumerate(LEGS):
        print(f"\n### {row['leg']}: {row['desc']} | prompt {row['prompt_tokens']} completion "
              f"{row['completion_tokens']} finish {row['finish']} ttft {row['ttft']-row['t0']:.1f} s "
              f"wall {row['end']-row['t0']:.1f} s engine {row['decode_tok_s']} tok/s")
        for tag, l in row["legs"].items():
            if l["wall_ms"] < 500:
                continue
            s = f"  {tag}: wall {l['wall_ms']/1000:.1f} s"
            if l.get("server_ms") is not None:
                s += f" server CPU {l['server_ms']:.0f} ms engine CPU {l['engine_ms']:.0f} ms"
            print(s)
        for b in row["blocks"]:
            if not b.get("dt_windows"):
                continue
            print(f"  engine: {b['dt_windows']} win {b.get('dt_ms_win')} ms/w {b.get('dt_tok_win')} tok/w "
                  f"| on-path {b.get('on_path')} of {b.get('spec_launches')} spec, gate {b.get('below_gate')}, "
                  f"undo {b.get('rolled_back')} | fresh {b.get('fresh_n')} w {b.get('fresh_ms')} ms "
                  f"{b.get('fresh_tok')} tok, spec {b.get('spec_n')} w {b.get('spec_ms')} ms {b.get('spec_tok')} tok "
                  f"| CPU experts {b.get('dt_cpu_experts')} ms swaps {b.get('dt_swaps')} wait {b.get('dt_wait')} "
                  f"cache {b.get('cache_pct')}% KV-RAM {b.get('kv_ram_mib')} MiB")
            if i in pl and k < len(reqs):
                ws = windows(reqs[k])
                k += 1
                if not ws:
                    continue
                t_on = mean([w["dt"] for w in ws if w["on"]] or [0])
                t_fr = mean([w["dt"] for w in ws if not w["on"]] or [0])
                print(f"  trace: {len(ws)} verdicts {mean(w['dt'] for w in ws):.2f} ms/w f_on "
                      f"{sum(w['on'] for w in ws)/len(ws):.3f} t_on {t_on:.2f} t_fresh {t_fr:.2f}")
                for d, n, msw, fon, ton, tfr, tw in deciles(ws):
                    print(f"   d{d} n{n:>3} {f(msw)} ms/w f_on {fon:.2f} t_on {f(ton)} t_fresh {f(tfr)} "
                          f"tok/w {tw:.2f}")
    if k != len(reqs):
        print(f"\nWARNING: {len(reqs)-k} trace sections unused")


if __name__ == "__main__":
    main()
