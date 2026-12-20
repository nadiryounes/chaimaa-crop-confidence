"""Synthetic image AUC with unequal cluster sizes, a tie, and stratified resampling."""
from collections import Counter
from random import Random
from math import isclose
# Synthetic data only. ID, binary label, score.
rows=[('a',1,.9),('a',1,.6),('b',1,.3),('c',0,.6),('d',0,.4)]
sizes=Counter(r[0] for r in rows)
def auc(count,equal):
    values=[(label,score,count[key]/(sizes[key] if equal else 1)) for key,label,score in rows]
    num=den=0.
    for label,score,w in values:
        if label!=1:continue
        for other,s,v in values:
            if other!=0:continue
            num+=w*v*((score>s)+.5*(score==s))
            den+=w*v
    return num/den
def run():
    cnt=Counter({k:1 for k in sizes})
    assert isclose(auc(cnt,False),3.5/6) and isclose(auc(cnt,True),1.75/4)
    rng=Random(42)
    for _ in range(100):
        draw=Counter(rng.choices(['a','b'],k=2)+rng.choices(['c','d'],k=2))
        assert sum(draw.values())==4
        assert all(0<=auc(draw,equal)<=1 for equal in (True,False))
    print('Synthetic example verified: image AUC = 0.583333, equal-ID-weighted image AUC = 0.437500.')
if __name__=='__main__':run()
