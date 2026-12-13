#!/bin/bash
# Hy4 --draft b6 gate: 200/200 ids, acceptance > 1.897, decode > 30.29 tok/s.
set -uo pipefail
TAG=b6gate
B=b60792b1e-dirty
H=/root/gfx-build/strata-scratch/hy4
TOK="/scratch/hy4/ids-8kb.txt"
K="--chunk 4096 --tokens $TOK --gen 200 --spec-fixed --spec-k 4 --spec-rv 1024"
REF="ref|TASKSET=14-27,42-55|12288|$K --draft dfly2"
B6="b6|HY4_B6_MODEL=/scratch/models/hy4-dfly2-b6/model.b6sk HY4_B6_DEV=0 HY4_PEER_RESERVE_MB=0 TASKSET=14-27,42-55|12288|$K --draft b6"
bash /root/gfx-build/strata-scratch/tools/hy4ab3.sh "$TAG" "$B" "$REF" "$B6" > "$H/$TAG.out" 2>&1
cat "$H/$TAG.out"
python3 - "$H" "$TAG" <<'PY'
import sys, re, pathlib
h, tag = sys.argv[1], sys.argv[2]
def ids(n):
    p = pathlib.Path(h)/f'out-{tag}-{n}'/'gen_ids.txt'
    return p.read_text().split() if p.exists() else []
r, g = ids('ref'), ids('b6')
k = next((i for i,(a,b) in enumerate(zip(r,g)) if a != b), min(len(r), len(g)))
print(f'GATE ids: {"PASS" if k==200 and len(r)>=200 and len(g)>=200 else "FAIL"} {k}/{min(len(r),len(g))}')
def metric(n, pat):
    p = pathlib.Path(h)/f'{tag}-{n}.log'
    if not p.exists(): return None
    m = re.findall(pat, p.read_text(errors='ignore'))
    return float(m[-1]) if m else None
acc = metric('b6', r'accepted drafts per step ([0-9.]+)')
print(f'GATE acceptance: {"PASS" if acc is not None and acc>1.897 else "FAIL"} {acc}')
tps = metric('b6', r'= ([0-9.]+) tok/s')
print(f'GATE tok/s: {"PASS" if tps is not None and tps>30.29 else "FAIL"} {tps}')
PY
