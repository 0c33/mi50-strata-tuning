import json,re,glob,sys
from statistics import median,mean
def rows(run):
    return [json.loads(l) for l in open(run+'/results.jsonl') if '"case"' in l and '"repeats"' not in l]
def stage(b):
    """sum waitA/B/CPU and totals from the two stage strings of one leg"""
    out={'s0':None,'s1':None,'wA':0,'wB':0,'wC':0}
    for key,s in (('s0',b['stages'][0]),('s1',b['stages'][1])):
        out[key]=float(re.search(r'total ([\d.]+) ms/window',s).group(1))
        out['wA']+=float(re.search(r'\bwaitA ([\d.]+)',s).group(1))
        out['wB']+=float(re.search(r'\bwaitB ([\d.]+)',s).group(1))
        out['wC']+=float(re.search(r'\bwaitCPU ([\d.]+)',s).group(1))
    return out
def arm(name,run):
    R=rows(run); print('\n### %s  %s'%(name,run))
    toks=[]; ans=[]
    for i,r in enumerate(R,1):
        d=[b['windows']*b['ms_per_window']/1000 for b in r['blocks']]
        st=[stage(b) for b in r['blocks']]
        toks.append(r['engine']['predicted_per_second'])
        ans.append(st[1]['s0'])
        print('req%d cache_n %6d prompt_n %4d ttft %7.2f win %d/%d ms/w %.2f/%.2f eng %.1f tok/s | s0 %.2f s1 %.2f | waitA/B/CPU %.2f+%.2f+%.2f=%.2f (leg1) %.2f+%.2f+%.2f=%.2f (leg2) | f_on %.2f/%.2f kv %4.0f MiB cache %.1f%%'%(
            i,r['engine']['cache_n'],r['engine']['prompt_n'],r['ttft_s'],r['blocks'][0]['windows'],r['blocks'][1]['windows'],
            r['blocks'][0]['ms_per_window'],r['blocks'][1]['ms_per_window'],r['engine']['predicted_per_second'],
            st[0]['s0'],st[0]['s1'],st[0]['wA'],st[0]['wB'],st[0]['wC'],st[0]['wA']+st[0]['wB']+st[0]['wC'],
            st[1]['wA'],st[1]['wB'],st[1]['wC'],st[1]['wA']+st[1]['wB']+st[1]['wC'],
            r['blocks'][0]['spec_n']/(r['blocks'][0]['spec_n']+r['blocks'][0]['fresh_n']),
            r['blocks'][1]['spec_n']/(r['blocks'][1]['spec_n']+r['blocks'][1]['fresh_n']),
            r['blocks'][1]['kv_ram_mib'],r['blocks'][1]['cache_pct']))
    print('  engine tok/s: %s  median %.1f  (all4 %.1f, last3 %.1f)'%(', '.join('%.1f'%t for t in toks),
          median(toks),median(toks),median(toks[1:])))
    print('  answer-leg stage0: %s median %.2f'%(', '.join('%.2f'%t for t in ans),median(ans)))
for name,run in [(sys.argv[i],sys.argv[i+1]) for i in range(1,len(sys.argv),2)]:
    arm(name,run)
