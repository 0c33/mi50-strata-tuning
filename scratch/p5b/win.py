import json,sys
from statistics import median
def med(d):
    R=[json.loads(l) for l in open(d+'/results.jsonl') if '"case"' in l and '"repeats"' not in l]
    return median(r['engine']['predicted_per_second'] for r in R), [round(r['engine']['predicted_per_second'],1) for r in R]
b,bv=med(sys.argv[1]); f,fv=med(sys.argv[2])
print('base %.1f %s | fw %.1f %s | %+.1f%%'%(b,bv,f,fv,100*(f/b-1)))
sys.exit(0 if f >= b*1.02 else 1)
