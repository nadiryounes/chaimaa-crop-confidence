"""Statistical core extracted from ENSET09; accepts arrays supplied by the caller.
No access to files, no study records, and no execution on import.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
SENS = np.array([.65,.8,.9,.95])

class Stop(Exception): pass

def say(*a): print(*a,flush=True)

def ok(v,m):
    if not v: raise Stop(m)

class OrderedGroups:
    """Independent AUC: aggregate both classes into ASCENDING distinct score groups.
    Sum P_j*(N_before_j+0.5*N_j), then divide by all pairs.
    Compute ROC specificity from DESCENDING cumulative sums over weighted groups.
    No ENSET08 Rank or archived calculation imported.
    """
    def __init__(self,y,s,mask=None):
        ix=np.flatnonzero(np.ones(len(y),bool) if mask is None else mask)
        _,code=np.unique(s[ix],return_inverse=True); code=code.ravel()
        pp=y[ix]==1
        self.p,self.pc=ix[pp],code[pp]
        self.n,self.nc=ix[~pp],code[~pp]
        self.m=int(code.max())+1
    def evaluate(self,w,roc=False):
        p=np.bincount(self.pc,weights=w[self.p],minlength=self.m)
        n=np.bincount(self.nc,weights=w[self.n],minlength=self.m)
        P=p.sum(); N=n.sum()
        ok(P>0 and N>0,'tirage_degenere')
        a=float(np.sum(p*(np.cumsum(n)-.5*n))/(P*N))
        if not roc:return a
        # Remove zero-positive groups only AFTER cumulative FP is computed.
        pp=p[::-1]; nn=n[::-1]
        cp=pp.cumsum(); cn=nn.cumsum()
        use=np.flatnonzero(pp>0); cp=cp[use]
        j=use[np.searchsorted(cp,SENS*P,side='left')]
        part=(SENS*P-(np.cumsum(pp)[j]-pp[j]))/pp[j]
        spec=1-(cn[j]-nn[j]+part*nn[j])/N
        return a,spec

def weight_stream(y,g,seed,n):
    names,inv=np.unique(g,return_inverse=True);inv=inv.ravel()
    sizes=np.bincount(inv)
    pos=np.bincount(inv,weights=y)>0
    i,j=np.flatnonzero(pos),np.flatnonzero(~pos)
    rng=np.random.Generator(np.random.PCG64(seed))
    yield np.ones(len(y),int),sizes[inv]
    for _ in range(n):
        cnt=np.bincount(np.concatenate([rng.choice(i,len(i),replace=True),rng.choice(j,len(j),replace=True)]),minlength=len(names))
        yield cnt[inv],sizes[inv]

def stats(v):
    ok(np.isfinite(v).all(),'statistics_non_finite')
    return dict(estimate=float(v[0]),ci95=np.percentile(v[1:],[2.5,97.5]).tolist(),valid=len(v)-1)

def derived(values):
    ans={}
    for a,b in [('C','B'),('A','F'),('B','F'),('C','A'),('A','D'),('B','D'),('C','D'),('F','D'),('HA','HX2'),('HA','HX3'),('HA','HX5'),('HA','D'),('HA','K')]:
        if a in values and b in values: ans[a+'-'+b]=values[a]-values[b]
    if 'C-B' in ans and 'A-F' in ans: ans['interaction']=ans['C-B']-ans['A-F']
    return ans

def analyse(y,g,scores,masks,n,seed,full=True):
    names=list(scores)
    rs={k:OrderedGroups(y,v) for k,v in scores.items()}
    auc={k:np.empty(n+1) for k in names}
    weighted={k:np.empty(n+1) for k in names if k!='K'}
    roc={k:np.empty((n+1,4)) for k in names if k!='K'}
    sub={b:{k:np.empty(n+1) for k in names if k!='K'} for b in masks} if full else {}
    rank_sub={b:{k:OrderedGroups(y,scores[k],masks[b]) for k in sub[b]} for b in sub}
    within={k:np.zeros(n+1) for k in names if k!='K'}
    for i,(w,size) in enumerate(weight_stream(y,g,seed,n)):
        for k,r in rs.items():
            if full and k!='K': auc[k][i],roc[k][i]=r.evaluate(w,True)
            else: auc[k][i]=r.evaluate(w)
            # Equal total image weight per released ID; not exam-level or patient-level prediction.
            if not full and k!='K': weighted[k][i]=r.evaluate(w/size)
        if full:
            den=w[y==1].sum()*w[y==0].sum()
            for b,rr in rank_sub.items():
                m=masks[b]
                for k,r in rr.items():sub[b][k][i]=r.evaluate(w)
                if b.startswith('band_'):
                    share=float(w[m&(y==1)].sum()*w[m&(y==0)].sum())/den
                    for k in rr:within[k][i]+=share*sub[b][k][i]
        if i and i%500==0:say('TIRAGES',seed,i,'/',n)
    return auc,roc,sub,within,weighted

def selftest():
    rng=np.random.default_rng(7654); n=50; trials=100
    for _ in range(trials):
        y=rng.integers(0,2,n);s=rng.integers(0,8,n).astype(float);w=rng.integers(0,5,n)
        if not w[y==0].sum() or not w[y==1].sum():continue
        r=OrderedGroups(y,s); a,sp=r.evaluate(w,True)
        ok(abs(a-roc_auc_score(y,s,sample_weight=w))<1e-12,'test_auc')
        # brute-force pairs and fractional traversal of occupied score groups.
        pp=np.flatnonzero(y==1);nn=np.flatnonzero(y==0)
        brute=sum(w[i]*w[j]*((s[i]>s[j])+.5*(s[i]==s[j])) for i in pp for j in nn)/(w[pp].sum()*w[nn].sum())
        ok(abs(a-brute)<1e-12,'test_paires')
        for t,v in zip(SENS,sp):
            target=t*w[pp].sum();fp=0.;seen=0.
            for k in sorted(set(s),reverse=True):
                p=w[(y==1)&(s==k)].sum(); ne=w[(y==0)&(s==k)].sum()
                if p and seen+p>=target:
                    fp+=ne*(target-seen)/p;break
                seen+=p;fp+=ne
            ok(abs(v-(1-fp/w[nn].sum()))<1e-12,'test_specificite')
    y=np.array([1,1,0,0,0]);g=np.array(['a','a','b','c','c'])
    a=list(weight_stream(y,g,42,10));ok(all(x[0][0]==x[0][1] and x[0][3]==x[0][4] for x in a),'test_clusters')
    ok(np.array_equal(a[0][1],[2,2,1,2,2]),'test_ponderation')
    say('TESTS_CPU_OK | 100 jeux avec ex aequo et poids nuls; AUC sklearn, paires et ROC naives')

if __name__ == '__main__':
    selftest()
