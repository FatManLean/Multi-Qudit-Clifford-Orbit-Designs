"""Tests T for local dimension d: submodules T of Z_d^6 (pairs A->B of index triples), indexed by (M,z).
M = Z_d^2 diag(e1,e2) g, e1|e2|d, z mod d/e2.  Coefficients are 0/1 for every d, even or odd."""
import numpy as np, itertools
from math import gcd
from fractions import Fraction
PERM=list(itertools.permutations(range(3)))
def submodules(d):
    seen={}
    divs=[e for e in range(1,d+1) if d%e==0]
    for e1 in divs:
        for e2 in divs:
            if e2%e1: continue
            # g ranges over SL2(Z_d) representatives: first row primitive (r,s), complete
            for r in range(d):
                for s in range(d):
                    if gcd(gcd(r,s),d)!=1: continue
                    # find t,u with r*u-s*t=1 mod d
                    for t in range(d):
                        ok=False
                        for u in range(d):
                            if (r*u-s*t)%d==1%d: ok=True;break
                        if ok:break
                    g=((r,s),(t,u))
                    M=frozenset(((e1*x*r+e2*y*t)%d,(e1*x*s+e2*y*u)%d) for x in range(d//e1) for y in range(d//e2))
                    if M not in seen: seen[M]=(e1,e2,g)
    return seen
def base_set(d,e1,e2,g,z):
    # k=0. (a,a')=(e1 y11,e2 y12)g ; q=(i-k+a, j-k+a+a'); e2((g q)_2+z y11)=0, e1 (g q)_1 - z e2 y12 =0 mod d
    (r,s),(t,u)=g
    y11=np.arange(d//e1); y12=np.arange(d//e2)
    Y1,Y2,I,J=np.meshgrid(y11,y12,np.arange(d),np.arange(d),indexing='ij')
    a=(e1*Y1*r+e2*Y2*t)%d; b=(e1*Y1*s+e2*Y2*u)%d
    q1=I+a; q2=J+a+b
    ok=((e2*((t*q1+u*q2)+z*Y1))%d==0)&((e1*(r*q1+s*q2)-z*e2*Y2)%d==0)
    I,J,a,b=I[ok],J[ok],a[ok],b[ok]
    A=np.stack([I,J,0*I],1); B=np.stack([(I+a)%d,(J+b)%d,(-a-b)%d],1)
    return A,B
def key(d,A,B):
    s=A[:,2:3]; A=(A-s)%d; B=(B-s)%d
    c=A[:,0]
    for x in (A[:,1],B[:,0],B[:,1],B[:,2]): c=c*d+x
    return np.sort(c).tobytes()
def classes(d):
    subs=submodules(d); T={}
    for M,(e1,e2,g) in subs.items():
        for z in range(d//e2):
            A,B=base_set(d,e1,e2,g,z)
            assert len(A)==d*d,(d,e1,e2,z,len(A))
            T[key(d,A,B)]=(A,B)
    ntests=len(T); reps=[]; seen=set()
    for k,(A,B) in T.items():
        if k in seen: continue
        reps.append((A,B))
        for p in PERM:
            for q in PERM:
                P,Q=A[:,p],B[:,q]
                seen.add(key(d,P,Q)); seen.add(key(d,Q,P))
    fix=[]
    for A,B in reps: fix.append(tuple(sorted(d*int((A[:,p]==B).all(1).sum()) for p in PERM)))
    return ntests,reps,fix     # fix[c] = sizes |T cap graph(pi)|
def target(d,f,n):
    D=d**n; return Fraction(sum(x**n for x in f),D*(D+1)*(D+2))
