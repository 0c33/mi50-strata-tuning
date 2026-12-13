import re,sys
from statistics import mean
def parse(p):
    o={0:[],1:[]}
    for l in open(p,errors='replace'):
        m=re.match(r'^(\d{9,}) card(\d) sclk=(\d+)Mhz mclk=(\d+)Mhz temp_mC=(-?\d+) power_uW=(-?\d+)',l)
        if m: o[int(m.group(2))].append((int(m.group(1)),int(m.group(3)),int(m.group(4)),int(m.group(5))/1000,int(m.group(6))/1e6))
    return o
S=parse(sys.argv[1]); segs=[(int(a),int(b),n) for a,b,n in (s.split(":") for s in sys.argv[2:])]
for a,b,n in segs:
    print('## arm %s  [%d..%d]'%(n,a,b))
    for c in (0,1):
        sel=[x for x in S[c] if a<=x[0]<=b]
        busy=[x for x in sel if x[4]>=40]
        act=[x for x in busy if x[1]>=1000]
        runs=[];cur=0;prev=None
        for x in busy:
            if x[2]==350:
                cur=cur+1 if prev is not None and x[0]==prev else 1; runs.append(cur); prev=x[0]
            else: prev=x[0]
        print(' card%d samples %d busy %d | 350/800/1000 %d/%d/%d | sclk>=1000: n=%d mclk1000 %d (%.0f%%) | sclk %4.0f pw %4.1f | max 350 run %d'%(
            c,len(sel),len(busy),sum(1 for x in busy if x[2]==350),sum(1 for x in busy if x[2]==800),sum(1 for x in busy if x[2]==1000),
            len(act),sum(1 for x in act if x[2]==1000),100*sum(1 for x in act if x[2]==1000)/max(1,len(act)),
            mean(x[1] for x in busy) if busy else 0, mean(x[4] for x in busy) if busy else 0, max(runs) if runs else 0))
