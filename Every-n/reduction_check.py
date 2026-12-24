#!/usr/bin/env python3
"""Numerical check of Lemma 12 (local dimension d = 2m, m odd).  Needs NumPy.   python3 -B reduction_check.py

1. The identity  Tr[(pi^+ (x) Y)(|Psi><Psi|)^{(x)3}] = Tr[Y pi rho^{(x)3}],  rho = Tr_A |Psi><Psi|, for random Psi, Y and all pi.
2. For the certified d = 6, n = 2 state of blocks.json: with C^6 = C^2 (x) C^3 by the Chinese remainder theorem, every
   reduced condition Tr(r_T pi rho^{(x)3}) equals its Haar value."""
import json, itertools, numpy as np
import verify as V
PERM=list(itertools.permutations(range(3)))
def P(p,dim):
    """operator moving tensor factor i to position p[i]"""
    M=np.zeros((dim**3,dim**3))
    for x in itertools.product(range(dim),repeat=3):
        y=[0]*3
        for i in range(3): y[p[i]]=x[i]
        M[np.ravel_multi_index(y,(dim,)*3),np.ravel_multi_index(x,(dim,)*3)]=1
    return M
def split3(X,a,b):
    """reorder (AB)(AB)(AB) -> (AAA)(BBB)"""
    i=np.arange((a*b)**3).reshape(a,b,a,b,a,b).transpose(0,2,4,1,3,5).ravel(); return X[np.ix_(i,i)]
# 1. the identity
rng=np.random.default_rng(1); a,b=2,3
Psi=rng.normal(size=a*b)+1j*rng.normal(size=a*b); Psi/=np.linalg.norm(Psi)
R=np.outer(Psi,Psi.conj()); rho=np.einsum('ixiy->xy',R.reshape(a,b,a,b))
X3=split3(np.kron(np.kron(R,R),R),a,b); r3=np.kron(np.kron(rho,rho),rho)
Y=rng.normal(size=(b**3,b**3))+1j*rng.normal(size=(b**3,b**3))
e1=max(abs(np.trace(np.kron(P(p,a).T,Y)@X3)-np.trace(Y@P(p,b)@r3)) for p in PERM)
print(f"identity, all six permutations: largest difference {e1:.1e}")
# 2. the certified d = 6, n = 2 state
rec=[r for r in json.load(open('blocks.json')) if (r['d'],r['n'])==(6,2)][0]; S=1<<rec['bits']; Psi=np.ones(1)
for blk in rec['blocks']:
    w=0
    for s,c in enumerate(blk['signs']):
        v=np.ones(1)
        for f in blk['factors']: v=np.kron(v,np.array([int(x)/S for x in f[s]]))
        w=w+c*v
    for _ in range(blk['power']): Psi=np.kron(Psi,w)
Psi/=np.linalg.norm(Psi); D=36
C=np.zeros((36,36))
for x1,x2 in itertools.product(range(6),repeat=2): C[np.ravel_multi_index((x1%2,x2%2,x1%3,x2%3),(2,2,3,3)),6*x1+x2]=1
Phi=(C@Psi).reshape(4,9); rho=Phi.T@Phi.conj(); r3=np.kron(np.kron(rho,rho),rho); worst=0; k=0
for T in V.family(3):
    rows=[tuple((v+x)%3 for v in w) for w in T for x in range(3)]; r1=np.zeros((27,27))
    for w in rows: r1[np.ravel_multi_index(w[3:],(3,3,3)),np.ravel_multi_index(w[:3],(3,3,3))]=1
    rT=np.kron(r1,r1).reshape([3]*12).transpose(0,3,1,4,2,5,6,9,7,10,8,11).reshape(729,729)
    for p in PERM:
        pi=P(p,9); piA=P(p,4)
        haar=sum(np.trace(piA.T@P(s,4))*np.trace(P(s,9)@rT) for s in PERM)/(D*(D+1)*(D+2))
        worst=max(worst,abs(np.trace(rT@pi@r3)-haar)/abs(haar)); k+=1
print(f"d = 6, n = 2: {k} reduced conditions, largest relative difference from the Haar value {worst:.1e}")
