#!/usr/bin/env python3
"""Theorem 4 and Lemma 11 of Design-Strength.pdf: explicit thresholds for single-orbit 4- and 5-designs, d = p an odd prime.  Python standard library.
  python3 -B thresholds45.py          (a few minutes; the enumerations for p = 13 are the slow part)
1. I_s = number of S_s x S_s classes of stochastic Lagrangian subspaces of F_p^(2s) (verify45.family checks their number).
2. The isotropic counts used in Lemma 11.
3. E < 1 in exact rational arithmetic, every square root rounded up, R = (p^n - 1)/2."""
import itertools, sys
from fractions import Fraction as Q
from math import comb, factorial, prod, isqrt
from functools import lru_cache
import verify45 as V
if not __debug__: raise SystemExit('assertions must be enabled')
@lru_cache(None)
def hermite(n):
    a,b=[1],[0,1]
    for k in range(1,n):
        c=[0]+b
        for i,v in enumerate(a): c[i]-=k*v
        a,b=b,c
    return tuple(b) if n else (1,)
@lru_cache(None)
def poly(u):
    if not u: return (1,)
    p=poly(u[:-1]); h=hermite(u[-1]); r=[0]*(len(p)+len(h)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(h): r[i+j]+=x*y
    return tuple(r)
@lru_cache(None)
def pairings(u):
    """perfect matchings of sum(u) slots with no pair inside a vertex"""
    return sum(v*prod(range(1,i,2)) for i,v in enumerate(poly(u)) if i%2==0)
def brute(u):
    s=[i for i,k in enumerate(u) for _ in range(k)]
    def rec(s): return 1 if not s else sum(rec(s[1:i]+s[i+1:]) for i in range(1,len(s)) if s[i]!=s[0])
    return rec(s)
assert all(pairings(tuple(sorted(u)))==brute(u) for u in ((3,3),(5,5),(2,3,3),(4,5,5),(7,7),(3,7,7,3),(1,3,3,5)))
def root(x,s=10**60): x=Q(x); return Q(isqrt(x.numerator*s*s//x.denominator)+1,s)
def E(m,p,n):
    """bound of Every-n Theorem 10 with degrees in m (dict degree -> count), R = (p^n-1)/2"""
    R=Q(p**n-1,2); D=Q(p)**n; M=sum(m.values()); s=Q(1,2)+4*D/(2*D-4*M)**2; degs=sorted(m)
    for k in range(1,max(degs)+1):
        be=mu=Q(0)
        for l in itertools.product(degs,repeat=k+1):
            if l[0]<k: continue
            u=tuple(sorted((l[0]-k,)+tuple(x-1 for x in l[1:]))); g=Q(comb(l[0],k)**2,prod(map(factorial,l))); P=pairings(u)
            be+=prod(m[x] for x in l)*g*(pairings(tuple(sorted(u+u)))-P*P); mu+=g*P*P
        s+=root((4*M)**(k-1)*be/R**k)
        if k>1: s+=root((4*M)**(k-1)*mu/R**(k-1))
    return s
I={}
for t,ps in ((3,(3,5,7,11,13)),(4,(3,5,7,11,13)),(5,(3,5))):
    for p in ps:
        cl,_=V.classes(t,p); I[t,p]=len(cl)+1; print(f"I_{t}({p}) = {I[t,p]}",flush=True)
for p in (5,7,11,13): assert I[3,p]==(p+9+2*(1 if p%3==1 else -1))//6
def maxiso(b,c,p):
    """dimension and number of the maximal totally isotropic subspaces containing (1,...,1) for diag(1^b,(-1)^c) over F_p"""
    a=b+c; sg=[1]*b+[-1]*c; one=tuple([1]*a); q=lambda v: sum(s*x*x for s,x in zip(sg,v))%p
    vecs=[v for v in itertools.product(range(p),repeat=a) if any(v) and q(v)==0 and sum(s*x for s,x in zip(sg,v))%p==0]
    best=(0,0)
    for r in range(1,a+1):
        found=set()
        for S in itertools.combinations(vecs,r-1):
            B=V.rref([one]+list(S),p)
            if len(B)==r and all(sum(s*x*y for s,x,y in zip(sg,u,w))%p==0 for u in B for w in B): found.add(B)
        if found: best=(r,len(found))
        else: break
    return best
for b,c,p,want in ((3,0,3,(1,1)),(4,1,3,(2,4)),(5,0,5,(2,6))):
    r=maxiso(b,c,p); print(f"(b,c)=({b},{c}) p={p}: maximal totally isotropic subspaces containing 1: dimension {r[0]}, number {r[1]}"); assert r==want
    assert (r[1]*p**(r[0]*3))**2<p**(3*(b+c))                 # support below p^(na/2) at n = 3, and the ratio improves with n
def least(m,p,n=2):
    while E(m,p,n)>=1: n+=1
    return n,E(m,p,n)
for t,p in ((4,3),(4,5),(4,7),(4,11),(4,13),(5,3),(5,5)):
    m={6:I[3,p]-1,8:I[4,p]-I[3,p]}
    if t==5: m[10]=I[5,p]-I[4,p]
    n,e=least(m,p); print(f"t={t} p={p} counts {m}: one orbit for every n >= {n}, E <= {float(e)+1e-6:.4f}",flush=True)
# every p >= 7: counts at most (p+11)/6 - 1, 2(p+1)(p^2+1), 2(p+1)(p^2+1)(p^3+1).  Each count is p^e times a factor that decreases in p, and R = p^n/2 times
# a factor that increases.  Variance terms are then p^(-k(n/2 - top)) and mean terms p^(-(k-1)(n - top)/2) times decreasing factors, top = largest e.
for t,n in ((4,16),(5,25)):
    p=7; m={6:Q(p+11,6)-1,8:2*(p+1)*(p*p+1)}
    if t==5: m[10]=2*(p+1)*(p*p+1)*(p**3+1)
    e=E(m,p,n); print(f"t={t} every prime p >= 7, n >= {n}: E <= {float(e)+1e-6:.4f} at p = 7",flush=True); assert e<1
    top={4:3,5:6}[t]; assert n>2*top
print("all checks passed")
