"""Run with Python 3.10+ on the extracted directory. No external modules."""
import csv, json, hashlib, math
from pathlib import Path
base=Path(__file__).resolve().parent
def load(n):return json.loads((base/n).read_text(encoding="utf-8"))
def require(x,key):
    if not x:raise ValueError(key)
def close(x,y):require(math.isclose(x,y,rel_tol=0,abs_tol=1.e-12),(x,y))
def f(x):return format(x,'.6f').replace('-','−')
def ci(v):return '['+', '.join(f(x) for x in v['ci95'])+']'
def check_tables():
    tables={}
    idx=load('index.json')
    require(set(idx)=={str(i) for i in range(1,10)}|{'S'+str(i) for i in range(1,26)},'table inventory')
    for k,v in idx.items():
        p=base/'tables'/('table_'+k+'.csv')
        require(hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256'],k)
        rows=list(csv.reader(p.read_text(encoding='utf-8').splitlines()))
        require(len(rows)==1+v['rows'] and len({len(r) for r in rows})==1,k)
        tables[k]=rows[1:]
    return tables
def main():
    t=check_tables()
    x=load('results.json')
    counts=x['pair_counts'];co=x['cohort']
    require(counts['all']==counts['same_band']+counts['different_bands']==co['positive_images']*(co['images']-co['positive_images']),'pair denominator')
    a,b,w=[x[k] for k in ('independent_reproduction','precision_check','equal_identifier_weight_sensitivity')]
    keys=['C-B','A-F','interaction','B-D','HA-HX2']
    for group,n in [(a,2000),(b,10000),(w,10000)]:
        m=w['model_auc'] if group is w else {**x['primary_auc'],**x['historical_auc']}
        c=group['contrasts']
        require(group['draws']==n and set(c)==set(keys),'draws')
        for k in keys:
            rec=c[k];lo,hi=rec['ci95'];require(rec['valid']==n and lo<=hi,k)
            if k=='interaction':expected=c['C-B']['estimate']-c['A-F']['estimate']
            else:
                s,r=k.split('-');expected=m[s]['estimate']-m[r]['estimate']
            close(expected,rec['estimate'])
    for k in keys[:3]:
        close(sum(t0[k]['estimate'] for t0 in x['components'].values()),a['contrasts'][k]['estimate'])
    for i,k in enumerate(keys):
        u,v,z=(y['contrasts'][k] for y in (a,b,w))
        require(t['S23'][i][1:]==[f(u['estimate']),ci(u),ci(v)],'S23 '+k)
        require(t['S24'][i][1:]==[f(z['estimate']),ci(z)],'S24 '+k)
    for i,k in enumerate(['F','A','B','C','D','HX2','HA']):
        z=w['model_auc'][k]
        require(t['S25'][i][1:]==[f(z['estimate']),ci(z)],'S25 '+k)
    print('34 table digests and shapes verified. All 15 contrast estimates, three pair decompositions and S23-S25 numeric cells agree.')
if __name__=='__main__': main()
