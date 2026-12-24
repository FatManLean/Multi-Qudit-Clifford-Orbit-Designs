import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
"""Numerical check of the charge lemma: dimensions of the irreducible constituents of U^(x)c, c = 2, 3 (eigenspaces of a random Hermitian element of the commutant)."""
import numpy as np, itertools, sys
from verify import family
from math import gcd
def weyl(d,n):
    w=np.exp(2j*np.pi/d); X=np.roll(np.eye(d),1,0); Z=np.diag(w**np.arange(d)); one=[[np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for b in range(d)] for a in range(d)]
    return one
def mults(H):
    e=np.sort(np.linalg.eigvalsh(H)); out=[];c=1
    for x,y in zip(e,e[1:]):
        if y-x<1e-7: c+=1
        else: out.append(c); c=1
    return sorted(out+[c])
rng=np.random.default_rng(1)
def charge2(d,n):
    D=d**n; W=weyl(d,1); H=0
    for e in [e for e in range(1,d+1) if d%e==0]:
        A1=sum(np.kron(W[a][b],W[a][b].conj().T) for a in range(0,d,e) for b in range(0,d,e))       # one particle, copies (1,2)
        A=A1.reshape([d]*4)
        T=A
        for _ in range(n-1): T=np.multiply.outer(T,A)
        if n>1: # reorder to (copy1 out..)(copy2 out..)(copy1 in..)(copy2 in..)
            k=4*n; T=T.transpose([4*i for i in range(n)]+[4*i+1 for i in range(n)]+[4*i+2 for i in range(n)]+[4*i+3 for i in range(n)])
        A=T.reshape(D*D,D*D); H=H+rng.normal()*(A+A.conj().T)
    return mults(H)
def charge3(d,n):
    D=d**n; idx=np.arange(d**3).reshape(d,d,d); H=np.zeros((D**3,D**3))
    fam=sorted(family(d),key=sorted); 
    for T in fam:
        R=np.array([[(v+x)%d for v in w] for w in T for x in range(d)]); r=np.zeros((d**3,d**3)); r[idx[R[:,3],R[:,4],R[:,5]],idx[R[:,0],R[:,1],R[:,2]]]=1
        c=rng.normal()/d**(1.5)
        if n==2:
            q=r.reshape([d]*6); q=np.multiply.outer(q,q).transpose(0,6,1,7,2,8,3,9,4,10,5,11).reshape(D**3,D**3); r=q
        H+=c*(r+r.T)
    return mults(H)
for d,n in ((2,1),(2,2),(4,1),(4,2),(6,1),(8,1),(8,2),(12,1),(16,1),(20,1),(24,1)):
    m=charge2(d,n); b=d**n*(1-2.**-n); print(f"charge 2 d={d} n={n} smallest {m[:4]} bound {b}"); assert m[0]>=b-1e-9
for d,n in ((3,1),(3,2),(6,1),(9,1),(12,1)):
    m=charge3(d,n); b=d**n*(1-3.**-n)/2; print(f"charge 3 d={d} n={n} smallest {m[:4]} bound {b}",flush=True); assert m[0]>=b-1e-9
