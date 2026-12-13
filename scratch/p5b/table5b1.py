import re, json
from statistics import mean
BUSY=40.0
def parse(path):
    out={0:[],1:[]}
    for line in open(path,errors='replace'):
        m=re.match(r'^(\d{9,}) card(\d) sclk=(\d+)Mhz mclk=(\d+)Mhz temp_mC=(-?\d+) power_uW=(-?\d+)',line)
        if m: out[int(m.group(2))].append((int(m.group(1)),int(m.group(3)),int(m.group(4)),int(m.group(5))/1000,int(m.group(6))/1e6))
    return out
def starts_from_log(path):
    st={};last=None
    for line in open(path,errors='replace'):
        m=re.match(r'^(\d{9,}) card0 ',line)
        if m: last=int(m.group(1))
        m=re.search(r'bench: turns: (?:idle (\d+) s, then )?request (\d)/3',line)
        if m: st[int(m.group(2))]=last+(int(m.group(1)) if m.group(1) else 0)
    return st
def stgs(path):
    raw=[]
    for line in open(path,errors='replace'):
        if 'decode GPU stages' in line:
            body=line.split('GDN layers:')[1].split('| QSA layers:')[0]
            def g(k):
                m=re.search(r'\b'+re.escape(k)+r' ([\d.]+)',body); return float(m.group(1)) if m else None
            tot=re.search(r'total ([\d.]+) ms/window over (\d+) windows',line)
            raw.append(dict(stage=1 if 'stage 1' in line else 0,
                 total=float(tot.group(1)),win=int(tot.group(2)),gemv=g('gemv'),outproj=g('out-proj'),
                 z=g('z'),hc0up=g('hc0 up'),waitA=g('waitA'),waitB=g('waitB'),waitCPU=g('waitCPU')))
    legs=[]
    for i in range(0,len(raw)-1,2):
        if raw[i]['stage']==0 and raw[i+1]['stage']==1:
            legs.append({'s0':raw[i],'total':raw[i+1]['total']})
    return legs
def stats(s,a,b):
    sel=[x for x in s if a<=x[0]<=b and x[4]>=BUSY]
    if not sel: return None
    n=len(sel)
    return dict(n=n, c350=sum(1 for x in sel if x[2]==350), c800=sum(1 for x in sel if x[2]==800),
                c1000=sum(1 for x in sel if x[2]==1000), sclk=mean(x[1] for x in sel), pw=mean(x[4] for x in sel),
                alln=len([x for x in s if a<=x[0]<=b]))
def dump(tag,S,run,starts,stagefile=None):
    R=[json.loads(l) for l in open(run+'/results.jsonl') if '"case"' in l]
    L=stgs(stagefile) if stagefile else []
    print('\n### '+tag)
    for k,r in enumerate(R,1):
        t0=starts[k]; d=[b['windows']*b['ms_per_window']/1000 for b in r['blocks']]
        for li,blk in enumerate(r['blocks']):
            a,b=(t0+r['ttft_s'],t0+r['ttft_s']+d[0]) if li==0 else (t0+r['wall_s']-d[1],t0+r['wall_s'])
            sg=L[(k-1)*2+li] if L else None
            row='| %d | %d | %.0f | %.2f |'%(k,li+1,blk['windows'],blk['ms_per_window'])
            row+= (' %.2f / %.2f |'%(sg['s0']['total'],sg['total']) if sg else ' n/a |')
            for c in (0,1):
                s=stats(S[c],a,b)
                row+=' %d/%d/%d, %4.0f, %4.1f |'%(s['c350'],s['c800'],s['c1000'],s['sclk'],s['pw']) if s else ' - |'
            print(row)
    if L:
        print('\nstage-0 fields per leg (3b):')
        for i,sg in enumerate(L):
            s0=sg['s0']
            print('leg%d  total s0 %.2f s1 %.2f | gemv %.2f out-proj %.2f z %.2f hc0_up %.2f | waitA %.2f waitB %.2f waitCPU %.2f'%(
                i+1,s0['total'],sg['total'],s0['gemv'],s0['outproj'],s0['z'],s0['hc0up'],s0['waitA'],s0['waitB'],s0['waitCPU']))
dump('3a',parse('/work/.lab/gpuq-out/20261123-005601-25677/log'),
     '/scratch/bench/p5-turn-a-20261123-005601',
     starts_from_log('/work/.lab/gpuq-out/20261123-005601-25677/log'))
dump('3b',parse('/scratch/p5/sysfs-b.log'),'/scratch/bench/p5-turn-b-20261123-010357',
     {1:1795395918,2:1795396136,3:1795396234},
     '/scratch/bench/p5-turn-b-20261123-010357/engine.log')
