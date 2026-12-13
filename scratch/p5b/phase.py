import re, json
from statistics import mean
def parse(path):
    out={0:[],1:[]}
    for line in open(path,errors='replace'):
        m=re.match(r'^(\d{9,}) card(\d) sclk=(\d+)Mhz mclk=(\d+)Mhz temp_mC=(-?\d+) power_uW=(-?\d+)',line)
        if m:
            out[int(m.group(2))].append((int(m.group(1)),int(m.group(3)),int(m.group(4)),int(m.group(5))/1000,int(m.group(6))/1e6))
    return out
def tab(S,label):
    print('\n##',label)
    for c in (0,1):
        s=S[c]
        busy=[x for x in s if x[4]>=40]
        print('card%d n=%d busy=%d idle=%d  busy mclk: %s'%(c,len(s),len(busy),len(s)-len(busy),
              {k:sum(1 for x in busy if x[2]==k) for k in (350,800,1000)}))
        # runs of 350 among busy samples (consecutive epochs)
        runs=[];cur=0;prev=None
        for x in busy:
            if x[2]==350:
                cur = cur+1 if (prev is not None and x[0]==prev) else 1
                runs.append(cur)
                prev=x[0]
            else: prev=x[0]
        print('   longest consecutive-epoch 350 run (busy): %d s; count busy350=%d'%(max(runs) if runs else 0,sum(1 for x in busy if x[2]==350)))
        # power by mclk
        for k in (350,800,1000):
            v=[x for x in busy if x[2]==k]
            if v: print('   busy mclk %4d: n=%3d mean sclk %4.0f mean power %5.1f mean temp %.1f'%(k,len(v),mean(x[1] for x in v),mean(x[4] for x in v),mean(x[3] for x in v)))
tab(parse('/work/.lab/gpuq-out/20261123-005601-25677/log'),'3a whole job')
tab(parse('/scratch/p5/sysfs-b.log'),'3b whole job')
# phase split for 3a: prefill vs decode, using request start epochs and timings
S=parse('/work/.lab/gpuq-out/20261123-005601-25677/log')
Z=[json.loads(l) for l in open('/scratch/bench/p5-turn-a-20261123-005601/results.jsonl') if '"case"' in l]
starts={1:1795395446,2:1795395655,3:1795395697+60}
print('\n## 3a phase split (busy samples only; counts 350/800/1000, sclk, power)')
phases=[]
for k,r in enumerate(Z,1):
    d=[b['windows']*b['ms_per_window']/1000 for b in r['blocks']]
    t0=starts[k]
    phases.append(('req%d prefill'%k, t0, t0+r['ttft_s']))
    phases.append(('req%d leg1'%k, t0+r['ttft_s'], t0+r['ttft_s']+d[0]))
    phases.append(('req%d mid'%k, t0+r['ttft_s']+d[0], t0+r['wall_s']-d[1]))
    phases.append(('req%d leg2'%k, t0+r['wall_s']-d[1], t0+r['wall_s']))
phases.append(('req3 idle60',starts[3]-60,starts[3]))
phases.sort(key=lambda p:p[1])
def stats(samples,a,b):
    sel=[x for x in samples if a<=x[0]<=b and x[4]>=40]
    if not sel: return 'no busy samples'
    n=len(sel)
    return 'n=%2d 350/800/1000=%2d/%2d/%2d sclk=%4.0f pw=%4.1f'%(n,
        sum(1 for x in sel if x[2]==350),sum(1 for x in sel if x[2]==800),sum(1 for x in sel if x[2]==1000),
        mean(x[1] for x in sel),mean(x[4] for x in sel))
for name,a,b in phases:
    print('%-14s %5.0fs  card0: %s | card1: %s'%(name,b-a,stats(S[0],a,b),stats(S[1],a,b)))
