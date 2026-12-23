#!/usr/bin/env python3
"""Large-n theorem: evaluates E(d,n) in exact rational arithmetic, always rounding up, and prints the least n with E < 1.
E decreases with n, so one orbit exists for every larger n as well.   python3 -B threshold.py 4 6 8 9 10"""
import sys, itertools
from fractions import Fraction as Q
from math import comb, factorial, isqrt, prod
from verify import family, shifted, PERM, B
def hermite(n):
    a,b=[1],[0,1]
    for k in range(1,n):
        c=[0]+b
        for i,v in enumerate(a): c[i]-=k*v
        a,b=b,c
    return b if n else a
def pairings(u):
    """perfect matchings of sum(u) slots with no pair inside one vertex = E prod He_{u_i}(x), x standard normal"""
    p=[1]
    for k in u:
        h=hermite(k); r=[0]*(len(p)+len(h)-1)
        for i,x in enumerate(p):
            for j,y in enumerate(h): r[i+j]+=x*y
        p=r
    return sum(v*prod(range(1,i,2)) for i,v in enumerate(p) if i%2==0)
def brute(u):
    s=[i for i,k in enumerate(u) for _ in range(k)]
    def rec(s): return 1 if not s else sum(rec(s[1:i]+s[i+1:]) for i in range(1,len(s)) if s[i]!=s[0])
    return rec(s)
assert all(pairings(u)==brute(u) for u in ((3,3),(5,5),(3,5,3,5),(2,3,3),(4,5,5),(2,5,3,2,5,3),(1,3,3,5)))
def root(x,s=10**12):
    """rational number at least sqrt(x)"""
    x=Q(x); return Q(isqrt(x.numerator*s*s//x.denominator)+1,s)
VAR={};MEAN={}
for k in range(1,7):
    for l in itertools.product((4,6),repeat=k+1):
        if l[0]>=k:
            u=(l[0]-k,)+tuple(x-1 for x in l[1:]); c2=Q(comb(l[0],k)**2,prod(map(factorial,l))); P=pairings(u)
            VAR[l]=c2*(pairings(u+u)-P*P); MEAN[l]=c2*P*P
def counts(d):
    """numbers m4, m6 of independent invariant harmonic quartics and sextics, n >= 2"""
    fam=sorted(family(d),key=sorted); assert len(fam)==B(d); all_=set(fam); left=set(fam); a3=0
    for T in fam:
        if T in left:
            a3+=1
            for p in PERM:
                for q in PERM:
                    X=shifted(d,[(w[p[0]],w[p[1]],w[p[2]],w[3+q[0]],w[3+q[1]],w[3+q[2]]) for w in T])
                    assert X in all_; left.discard(X)            # the family is closed under S3 x S3
    div=sum(d%e==0 for e in range(1,d+1)); a2=(div+(isqrt(d)**2==d))//2
    return a2-1,a3-a2
def R(d,n):
    if d==9: return 9**n-3**n
    p=next(p for p in range(2,d) if d%p==0); return p**(2*n)-1
def E(d,n,m4,m6):
    D=d**n; m=m4+m6; r=2*root(m); s=Q(1,2)
    if D<=2*m: return Q(9)
    for k in range(1,7):
        s+=r**(k-1)*root(sum(VAR[l]*prod(m4 if x==4 else m6 for x in l) for l in VAR if len(l)==k+1)/Q(R(d,n)**k))
        if k>1: s+=r**(k-1)*root(sum(MEAN[l] for l in MEAN if len(l)==k+1)/Q(R(d,n)**(k-1)))
    return s+Q(4*D,(2*D-4*m)**2)
def least(d):
    m4,m6=counts(d); n=2
    while E(d,n,m4,m6)>=1: n+=1
    return m4,m6,n,E(d,n,m4,m6)
if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions must be enabled')
    for d in map(int,sys.argv[1:]):
        m4,m6,n,e=least(d); print(f"d={d} m4={m4} m6={m6} n0={n} E={float(e):.4f}",flush=True)
