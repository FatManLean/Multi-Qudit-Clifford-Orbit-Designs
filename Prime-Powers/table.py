import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
"""Thresholds from the bound E' with one class per order s | d (sizes from the exact traces)."""
import sys, functools, itertools
from split import *
from traces import tr, g
TR=functools.lru_cache(None)(tr)
def fac(d):
    f=[];p=2
    while d>1:
        k=0
        while d%p==0: d//=p;k+=1
        if k: f.append((p,k))
        p+=1
    return f
def cs(d,safe=False):
    f=fac(d); out={}
    for ex in itertools.product(*[range(k+1) for _,k in f]):
        s=prod(p**i for (p,_),i in zip(f,ex))
        if safe: out[s]=prod(g(p,k,i)-(g(p,k,i-1) if i else 0) for (p,k),i in zip(f,ex)); continue
        t=0
        for j in range(4): t+=prod(TR(p,k)[i][j]-(TR(p,k)[i-1][j] if i else 0) for (p,k),i in zip(f,ex))
        assert t%4==0; out[s]=t//4
    return out
KF=[2,2.25,2.5,3,3.5,4,5,6,8,10,14,20,30]
def optimize(C,D):
    J=len(C); cur=[3.]+[6.]*(J-1); val=fbound(C,D,cur)
    for sw in range(4):
        ch=False
        for j in range(J):
            for k in KF:
                t=cur[:]; t[j]=k; v=fbound(C,D,t)
                if v<val-1e-9: val=v;cur=t;ch=True
        if not ch: break
    return val,cur
def layout2(d,n,c):
    S=sorted([s for s in c if s>1],key=lambda s:N(s,n)); q4=(len(c)+1)//2-1; ch=Rch(d,n); L=[]; used=0
    for s in S: L.append((1,c[s]-1,1/min(N(s,n),ch)))     # at most one quartic in each class (Lemma 7)
    return L
def run(d,safe=False,lo=2,hi=30,maxcl=3):
    c=cs(d,safe)
    for n in range(lo,hi):
        L=layout2(d,n,c); b=(99.,)
        for ncl in range(1,min(maxcl,len(L))+1):
            for cuts in itertools.combinations(range(1,min(len(L),5)),ncl-1):
                C=coarsen(L,cuts); v,cur=optimize(C,Q(d)**n)
                if v<b[0]: b=(v,cur,C,cuts)
            if b[0]<.97: break
        if b[0]<.999:
            ex=bound(b[2],Q(d)**n,[Q(x) for x in b[1]]); assert abs(float(ex)-b[0])<1e-6,(float(ex),b[0])
            if ex<1: return n,round(float(ex)+5e-5,4),b[1],[(x[0],x[1]) for x in b[2]],b[3]
if __name__=='__main__':
    from every_d_N import Nold
    for a in sys.argv[1:]:
        safe=a.endswith('s'); a=a.rstrip('s'); d=eval(a.replace('^','**')); r=run(d,safe); print(f"d={a}{' (safe)' if safe else ''} old N={Nold(d)} n0={r}",flush=True)
