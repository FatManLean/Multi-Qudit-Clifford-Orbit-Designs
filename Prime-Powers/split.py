import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
"""Bound E'(d,n) with one class of equations per divisor s > 1 of d (exact rational arithmetic, rounded up).
Class s: invariant harmonic forms that see the Weyl operators of order s but none of smaller sector dimension.
size <= (quartics) + (c(s)-1 sextics); relative flattening bound eps_s^2 = 1/min(N_s, R_ch)."""
import sys, itertools
from fractions import Fraction as Q
from math import comb, factorial, prod, isqrt, gcd
from functools import lru_cache
from threshold import pairings
def root(x,s=10**45):
    x=Q(x); return Q(isqrt(x.numerator*s*s//x.denominator)+1,s)
from classes import sizes, divisors
@lru_cache(None)
def PV(u): return pairings(u+u)-pairings(u)**2
@lru_cache(None)
def PM(u): return pairings(u)
def primes(s): return [p for p in range(2,s+1) if s%p==0 and all(p%q for q in range(2,p))]
def N(s,n): 
    r=Q(s)**(2*n)
    for p in primes(s): r*=1-Q(1,p**(2*n))
    return r
def Rch(d,n):
    D=Q(d)**n; r=2*D
    if d%2==0: r=min(r,2*D*(1-Q(1,2**n)))
    if d%3==0: r=min(r,D*(1-Q(1,3**n)))
    return r
def merge(cl,groups): return cl
def bound(classes,D,kap,detail=False):
    """classes: list of (m4,m6,eps2) ; kap: radii factors (r_X = kap_X sqrt(m_X))"""
    J=len(classes); M=[a+b for a,b,_ in classes]; e2=[Q(x[2]) for x in classes]; r=[k*root(m) for k,m in zip(kap,M)]
    tot=root(sum(1/Q(k)**2 for k in kap)); R2=sum(x*x for x in r)
    if 2*D<=R2: return Q(99)
    tot+=Q(4*D)/(2*D-R2)**2; m={4:[c[0] for c in classes],6:[c[1] for c in classes]}
    for k in range(1,7):
        for X in range(J):
            for Y in itertools.combinations_with_replacement(range(J),k):
                mult=factorial(k)
                for j in range(J): mult//=factorial(Y.count(j))
                idx=sorted([X]+list(Y),key=lambda j:-e2[j])                    # worst first
                var=Q(0); mean=Q(0)
                for l in itertools.product((4,6),repeat=k+1):
                    cnt=m[l[0]][X]*prod(m[a][j] for a,j in zip(l[1:],Y))
                    if cnt==0 or l[0]<k: continue
                    u=(l[0]-k,)+tuple(sorted(x-1 for x in l[1:])); g=Q(comb(l[0],k)**2,prod(map(factorial,l)))
                    var+=cnt*g*PV(u); mean+=g*PM(u)**2
                if var==0: continue
                ev=prod(e2[j] for j in idx)/e2[idx[0]]                         # 2k+2 vertices, two copies of each; the ends are the two copies of the worst one
                rr=mult*prod(r[j] for j in Y)/r[X]
                tot+=rr*root(var*ev)
                if k>1:
                    em=prod(e2[j] for j in idx[2:])
                    tot+=rr*root(mean*em)
                if tot>50: return Q(99)
    return tot
def layout(d,n,cap=True):
    c,_=sizes(d); tau=len(divisors(d)); q4=(tau+1)//2-1; ch=Rch(d,n); out=[]
    S=sorted([s for s in divisors(d) if s>1],key=lambda s:N(s,n)); used=0
    from threshold import counts
    for s in S:
        a=1 if used<q4 else 0; used+=a; out.append([a,c[s]-1,1/min(N(s,n),ch),s])
    return out
def coarsen(L,cuts):
    """merge consecutive classes; the worst eps is kept"""
    out=[];p=0
    for q in list(cuts)+[len(L)]:
        G=L[p:q]; p=q; out.append((sum(g[0] for g in G),sum(g[1] for g in G),max(g[2] for g in G)))
    return out
KS=[Q(9,4),Q(5,2),Q(3),Q(7,2),Q(4),Q(5),Q(6),Q(8),Q(10),Q(14)]
def best(d,n,m6=None,verbose=False):
    L=layout(d,n); D=Q(d)**n; bst=(Q(99),)
    for ncl in (1,2,3):
        if ncl>len(L): break
        for cuts in itertools.combinations(range(1,len(L)),ncl-1):
            C=coarsen(L,cuts)
            if m6 is not None: C=[(a,min(b,m6),e) for a,b,e in C]
            ks=[KS]*ncl if ncl>1 else [[Q(2),Q(9,4),Q(5,2),Q(3)]]
            cur=[Q(3)]*ncl if ncl>1 else [Q(2)]; val=bound(C,D,cur)
            for sweep in range(3):
                ch=False
                for j in range(ncl):
                    for k in ks[j]:
                        t=cur[:]; t[j]=k; v=bound(C,D,t)
                        if v<val: val=v; cur=t; ch=True
                if not ch: break
            if val<bst[0]: bst=(val,cur,cuts,C)
    return bst
@lru_cache(None)
def shapes_(k):
    out=[]
    for l in itertools.product((4,6),repeat=k+1):
        if l[0]<k: continue
        u=(l[0]-k,)+tuple(sorted(x-1 for x in l[1:])); g=Q(comb(l[0],k)**2,prod(map(factorial,l))); out.append((l,float(g*PV(u)),float(g*PM(u)**2)))
    return out
def fbound(classes,D,kap):
    from math import sqrt
    J=len(classes); M=[a+b for a,b,_ in classes]; e2=[float(x[2]) for x in classes]; kap=[float(k) for k in kap]; r=[k*sqrt(m) for k,m in zip(kap,M)]; m={4:[c[0] for c in classes],6:[c[1] for c in classes]}
    R2=sum(x*x for x in r); 
    if 2*D<=4*R2: return 99.
    tot=sqrt(sum(1/k**2 for k in kap))+float(Q(4*D)/(2*D-int(R2)-1)**2)
    for k in range(1,7):
        for X in range(J):
            for Y in itertools.combinations_with_replacement(range(J),k):
                mult=factorial(k)
                for j in range(J): mult//=factorial(Y.count(j))
                idx=sorted([X]+list(Y),key=lambda j:-e2[j]); var=mean=0.
                for l,v,mu in shapes_(k):
                    cnt=m[l[0]][X]
                    for a,j in zip(l[1:],Y): cnt*=m[a][j]
                    if cnt: var+=cnt*v; mean+=mu
                if var==0: continue
                rr=mult*prod(r[j] for j in Y)/r[X]; tot+=rr*sqrt(var*prod(e2[j] for j in idx)/e2[idx[0]])
                if k>1: tot+=rr*sqrt(mean*prod(e2[j] for j in idx[2:]))
        if tot>99: return 99.
    return tot
if __name__=='__main__':
    from threshold import counts
    for d in map(int,sys.argv[1:]):
        m4,m6=counts(d); 
        for n in range(2,20):
            b=best(d,n,m6)
            if b[0]<1: print(f"d={d} m4={m4} m6={m6} n0={n} E'={float(b[0]):.4f} kappa={[str(x) for x in b[1]]} classes={[(a,c,float(1/e)) for a,c,e in b[3]]}",flush=True); break

