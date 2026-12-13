# lookup_sim.py PROMPT_IDS GEN_IDS: how many tokens a prompt-lookup (n-gram copy) drafter would get accepted per verify step
import sys
P = open(sys.argv[1]).read().split(); G = open(sys.argv[2]).read().split()
for nmin, K in ((3, 4), (2, 4), (3, 8), (2, 8), (4, 16)):
    i, steps, acc_tot, hits = 0, 0, 0, 0
    while i < len(G):
        ctx = P + G[:i]; best = []
        for n in range(6, nmin - 1, -1):          # longest suffix match first, most recent occurrence
            if len(ctx) < n + 1: continue
            suf = ctx[-n:]
            for j in range(len(ctx) - n - 1, -1, -1):
                if ctx[j:j + n] == suf:
                    best = ctx[j + n:j + n + K]; break
            if best: break
        acc = 0
        for k, t in enumerate(best):
            if i + k < len(G) and G[i + k] == t: acc += 1
            else: break
        hits += 1 if best else 0
        steps += 1; acc_tot += acc; i += acc + 1   # each step emits the accepted drafts + 1 verified token
    print(f'nmin={nmin} K={K:2d}: steps {steps:3d} for {len(G)} tokens = {len(G)/steps:.2f} tok/step, proposals at {hits}/{steps} steps')
