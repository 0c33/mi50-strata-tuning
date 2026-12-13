#!/usr/bin/env python3
# evalcmp.py REF.txt NEW.txt : compare two --eval dumps (top-1 agreement, PPL, |dNLL|, KL(ref||new) over the union of top-32)
import sys, math
def load(p):
    d = {}
    for line in open(p):
        f = line.split()
        pos, am, nll, lse = int(f[0]), int(f[1]), float(f[2]), float(f[3])
        tk = {int(a): float(b) for a, b in (x.split(':') for x in f[4:])}
        d[pos] = (am, nll, lse, tk)
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
agree = sum(1 for p in common if a[p][0] == b[p][0])
nll_a = sum(a[p][1] for p in common) / len(common); nll_b = sum(b[p][1] for p in common) / len(common)
dn = [abs(a[p][1] - b[p][1]) for p in common]
kl = []
for p in common:
    ta, tb = a[p][3], b[p][3]; la, lb = a[p][2], b[p][2]
    keys = set(ta) & set(tb)
    kl.append(sum(math.exp(ta[k] - la) * ((ta[k] - la) - (tb[k] - lb)) for k in keys))
kl.sort(); dn.sort()
print(f'positions {len(common)}: top-1 agreement {agree}/{len(common)} = {100*agree/len(common):.3f} %')
print(f'PPL ref {math.exp(nll_a):.4f} new {math.exp(nll_b):.4f} (rel {100*(math.exp(nll_b)/math.exp(nll_a)-1):+.4f} %)')
print(f'|dNLL| mean {sum(dn)/len(dn):.2e} p99 {dn[int(0.99*len(dn))]:.2e} max {dn[-1]:.2e}; KL(top-32) mean {sum(kl)/len(kl):.2e} p99 {kl[int(0.99*len(kl))]:.2e} max {kl[-1]:.2e}')
