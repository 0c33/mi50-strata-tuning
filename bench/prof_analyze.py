#!/usr/bin/env python3
"""prof_analyze.py - a rocprofv3 kernel trace (csv) of one Strata prompt read -> where each GPU's time goes.

  prof_analyze.py <kernel_trace.csv> [--top 40] [--from-big-gap]

Per agent (GPU): the busy union, the idle gaps (bubbles), the time per kernel class and the top kernels by total
time.  The read is the span from the first to the last kernel of the trace on that agent (the attach window holds one
read plus a little decode).  Classes are regexes over the demangled kernel name.
"""
import csv
import re
import sys
from collections import defaultdict

CLASSES = [
    ("expert MMQ (llama.cpp mul_mat_q)", r"mul_mat_q|mmq|moe_mmq|mul_mat_vec_q|quantize_mmq|quantize_q8"),
    ("dense GEMM rocBLAS/Tensile", r"^Cijk|rocblas|Tensile|gemm|gemv"),
    ("QSA attention K1 (pattn)", r"pattn"),
    ("QSA indexer/select/topk", r"qsa|index|topk|top_k|select"),
    ("GDN (delta net)", r"gdn|delta|conv1d|chunk_scan|recur"),
    ("hyper-connections", r"\bhc_|hyper|hc[A-Z_]|_hc"),
    ("MoE routing/gather/scatter", r"route|router|gather|scatter|permut|moe|expert|combine"),
    ("norm/act/elementwise", r"norm|silu|swiglu|gelu|act|add|mul|scale|copy|convert|cast|fill|memset"),
    ("attention other", r"attn|rope|softmax|flash"),
    ("PLE/embedding", r"ple|embed"),
]


def cls(name):
    n = name.lower()
    for c, rx in CLASSES:
        if re.search(rx, n if c != "hyper-connections" else name):
            return c
    return "other"


def short(name, k=110):
    n = re.sub(r"\(.*", "", name)          # drop the argument list
    n = re.sub(r"\s+", " ", n)
    return n[:k]


def main():
    path = sys.argv[1]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 40
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        print("empty trace"); return
    keys = rows[0].keys()
    kn = "Kernel_Name" if "Kernel_Name" in keys else [k for k in keys if "name" in k.lower()][0]
    ag = "Agent_Id" if "Agent_Id" in keys else [k for k in keys if "agent" in k.lower()][0]
    by = defaultdict(list)
    for r in rows:
        try:
            s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        except (KeyError, ValueError):
            continue
        if e > s:
            by[r[ag]].append((s, e, r[kn], r.get("Queue_Id", "?")))
    t_all0 = min(s for v in by.values() for s, _, _, _ in v)
    for agent in sorted(by):
        ev = sorted(by[agent])
        t0, t1 = ev[0][0], max(e for _, e, _, _ in ev)
        span = (t1 - t0) / 1e6
        # busy union and gaps
        busy, cur_s, cur_e, gaps = 0, ev[0][0], ev[0][1], []
        for s, e, _, _ in ev[1:]:
            if s > cur_e:
                busy += cur_e - cur_s
                gaps.append((s - cur_e, cur_e))
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        busy += cur_e - cur_s
        tot = defaultdict(float); cnt = defaultdict(int); ktot = defaultdict(float); kcnt = defaultdict(int)
        for s, e, n, _ in ev:
            d = (e - s) / 1e6
            tot[cls(n)] += d; cnt[cls(n)] += 1
            ktot[short(n)] += d; kcnt[short(n)] += 1
        ksum = sum(tot.values())
        big = sorted(gaps, reverse=True)
        g_small = sum(g for g, _ in gaps if g < 50_000) / 1e6
        g_mid = sum(g for g, _ in gaps if 50_000 <= g < 5_000_000) / 1e6
        g_big = sum(g for g, _ in gaps if g >= 5_000_000) / 1e6
        queues = sorted(set(q for _, _, _, q in ev))
        print(f"\n=== agent {agent}: {len(ev)} kernels on queues {queues}, span {span:.1f} ms "
              f"(from +{(t0 - t_all0) / 1e6:.1f} ms), busy {busy / 1e6:.1f} ms ({busy / 1e6 / span * 100:.1f} %), "
              f"kernel-sum {ksum:.1f} ms (overlap {max(0.0, ksum - busy / 1e6):.1f})")
        print(f"    gaps: <50us {g_small:.1f} ms, 50us-5ms {g_mid:.1f} ms, >=5ms {g_big:.1f} ms; the 8 largest: "
              + ", ".join(f"{g / 1e6:.1f}@+{(at - t0) / 1e6:.0f}" for g, at in big[:8]))
        for c in sorted(tot, key=tot.get, reverse=True):
            print(f"    {tot[c]:9.1f} ms {tot[c] / ksum * 100:5.1f} %  {cnt[c]:6d}  {c}")
        print(f"  top {top} kernels:")
        for k in sorted(ktot, key=ktot.get, reverse=True)[:top]:
            print(f"    {ktot[k]:9.1f} ms {ktot[k] / ksum * 100:5.1f} % n={kcnt[k]:5d} avg {ktot[k] / kcnt[k] * 1000:8.1f} us  [{cls(k)[:14]}] {k}")


if __name__ == "__main__":
    main()
