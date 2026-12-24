#!/usr/bin/env python3
"""Exact weighted projective 3-design in every dimension D from half-supported states (Proposition 9).  NumPy.
States: for each row r of [H; -H] (H Hadamard of order 4m >= D, first D columns), support E_r = {x : r_x = +1}, phases exp(2 pi i j b_x / N)
with {b_x} a set whose 3-fold sums are distinct mod N, j in Z_N; plus the basis states with weight 2m (unnormalised moments).
    python3 -B small3.py 24        checks all D <= 24"""
import sys, itertools, numpy as np
from math import comb
from functools import lru_cache
def hadamard(o):
    if o in (1,2): return np.array([[1]]) if o==1 else np.array([[1,1],[1,-1]])
    q=o-1
    if q%4==3 and all(q%i for i in range(2,int(q**.5)+1)):                       # Paley I, q prime
        s={x*x%q for x in range(1,q)}; ch=lambda x: 0 if x%q==0 else (1 if x%q in s else -1)
        H=np.ones((o,o),int); 
        for i in range(q):
            for j in range(q): H[i+1,j+1]=ch(j-i) if i!=j else -1
        assert (H@H.T==o*np.eye(o)).all(); return H
    return np.kron(hadamard(2),hadamard(o//2))
def order(D):
    o=4
    while True:
        if o>=D:
            try: H=hadamard(o); 
            except Exception: H=None
            if H is not None and (H@H.T==o*np.eye(o)).all(): return H
        o+=4
def irreducible(q):
    """primitive cubic over F_q, q prime: x^3 = a x^2 + b x + c with x of order q^3-1"""
    N=q**3-1; f=[p for p in range(2,N+1) if N%p==0 and all(p%i for i in range(2,int(p**.5)+1))]
    def mul(u,v,m):
        r=[0]*5
        for i,x in enumerate(u):
            for j,y in enumerate(v): r[i+j]+=x*y
        for k in (4,3):
            t=r[k]; r[k]=0
            for i in range(3): r[k-3+i]+=t*m[i]
        return [x%q for x in r[:3]]
    def pw(e,m):
        r=[1,0,0]; b=[0,1,0]
        while e:
            if e&1: r=mul(r,b,m)
            b=mul(b,b,m); e>>=1
        return r
    for m in itertools.product(range(q),repeat=3):
        if m[0] and pw(N,m)==[1,0,0] and all(pw(N//p,m)!=[1,0,0] for p in f): return m,mul
@lru_cache(None)
def b3(k):
    """(N, b): k residues mod N with distinct 3-fold sums (up to order).  Greedy for k <= 3, Bose-Chowla otherwise."""
    if k==1: return 1,(0,)
    if k==2: return 4,(0,1)
    q=next(p for p in range(k,2*k+2) if all(p%i for i in range(2,int(p**.5)+1))); m,mul=irreducible(q); e=[1,0,0]; out=[]
    for i in range(q**3-1):
        if e[2]==0 and e[1]==1: out.append(i)                                     # theta + a
        e=mul(e,[0,1,0],m)
    assert len(out)==q; b=tuple(out[:k]); N=q**3-1
    assert len({sum(c)%N for c in itertools.combinations_with_replacement(b,3)})==comb(k+2,3); return N,b
def design(D):
    H=order(D); R=np.vstack([H,-H])[:,:D]; m=len(H)//4; V=[]; w=[]
    for r in R:
        E=np.flatnonzero(r>0)
        if len(E)==0: continue
        N,b=b3(len(E)); X=np.zeros((N,D),complex); X[:,E]=np.exp(2j*np.pi*np.outer(np.arange(N),b)/N); V.append(X); w.append(np.full(N,1/N))
    V.append(np.eye(D)*(2*m)**(1/6)); w.append(np.ones(D)); return V,w,len(H)
def check(D,rng):
    V,w,o=design(D); size=sum(len(x) for x in V); tot=sum((ww*(abs(X)**2).sum(1)**3).sum() for X,ww in zip(V,w)); dev=0
    for _ in range(12):                                                          # E |<phi|psi>|^6 for random phi must be the Haar value; 12 random tests of the third moment
        f=rng.normal(size=D)+1j*rng.normal(size=D); f/=np.linalg.norm(f); s=sum((ww*abs(X.conj()@f)**6).sum() for X,ww in zip(V,w))/tot; dev=max(dev,abs(s*comb(D+2,3)-1))
    print(f"D={D} Hadamard order {o} states={size} D^4+D={D**4+D} D^4/4={D**4/4:.0f} lower bound={D*D*(D+1)//2} deviation={dev:.1e}",flush=True); assert dev<1e-10
rng=np.random.default_rng(0)
for D in range(3,int(sys.argv[1])+1): check(D,rng)
