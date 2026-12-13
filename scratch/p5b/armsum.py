import json,re,sys
from statistics import median
def stage(s):
    return dict(total=float(re.search(r'total ([\d.]+) ms/window',s).group(1)),
                wA=float(re.search(r'\bwaitA ([\d.]+)',s).group(1)),
                wB=float(re.search(r'\bwaitB ([\d.]+)',s).group(1)),
                wC=float(re.search(r'\bwaitCPU ([\d.]+)',s).group(1)))
for a in sys.argv[1:]:
    name,run=a.split('=',1)
    R=[json.loads(l) for l in open(run+'/results.jsonl') if '"case"' in l and '"repeats"' not in l]
    tok=[r['engine']['predicted_per_second'] for r in R]
    ms1=[r['blocks'][0]['ms_per_window'] for r in R]; ms2=[r['blocks'][1]['ms_per_window'] for r in R]
    s01=[stage(r['blocks'][0]['stages'][0]) for r in R]; s11=[stage(r['blocks'][0]['stages'][1]) for r in R]
    s02=[stage(r['blocks'][1]['stages'][0]) for r in R]; s12=[stage(r['blocks'][1]['stages'][1]) for r in R]
    def m(d,k): return median(x[k] for x in d)
    print('%s tok/s %s med %.1f | leg1 %.1f ms/w s0 %.2f s1 %.2f wA %.2f wB %.2f wCPU %.2f | leg2 %.1f ms/w s0 %.2f s1 %.2f wA %.2f wB %.2f wCPU %.2f'%(
        name, '/'.join('%.1f'%x for x in tok), median(tok), median(ms1), m(s01,'total'), m(s11,'total'),
        m(s01,'wA')+m(s11,'wA'), m(s01,'wB')+m(s11,'wB'), m(s01,'wC')+m(s11,'wC'),
        median(ms2), m(s02,'total'), m(s12,'total'), m(s02,'wA')+m(s12,'wA'), m(s02,'wB')+m(s12,'wB'), m(s02,'wC')+m(s12,'wC')))
