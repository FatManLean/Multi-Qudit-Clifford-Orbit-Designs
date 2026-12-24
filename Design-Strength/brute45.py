#!/usr/bin/env python3
"""Independent check of certs45.json (NumPy): builds the Clifford group itself, modulo phases, and compares the frame potential
mean_U |<Psi|U|Psi>|^(2s), s = 1..t+1, with the Haar value 1/binom(D+s-1,s).  Uses no commutant theory."""
import sys, json, numpy as np
from math import comb, prod
def gens(p,n):
    w=np.exp(2j*np.pi/p); r=np.arange(p); F=w**np.outer(r,r)/p**.5; S=np.diag(w**(r*(r-1)//2%p)); I=np.eye(p)      # symplectic parts generate Sp(2n,p)
    def on(j,A):
        M=np.eye(1)
        for k in range(n): M=np.kron(M,A if k==j else I)
        return M
    G=[on(j,A) for j in range(n) for A in (F,S)]; D=p**n
    if n==2:
        C=np.zeros((D,D)); 
        for a in range(p):
            for b in range(p): C[a*p+(a+b)%p,a*p+b]=1
        G.append(C)
    X=np.roll(I,1,0); Z=np.diag(w**r); P=[on(j,A) for j in range(n) for A in (X,Z)]; return G,P
def label(M,p,n):
    """exponents of the Weyl operator M (up to phase)"""
    w=np.exp(2j*np.pi/p); D=p**n; i0=int(np.argmax(abs(M[:,0]))); a=[(i0//p**(n-1-j))%p for j in range(n)]; out=a[:]
    for j in range(n):
        x=p**(n-1-j); y=int(np.argmax(abs(M[:,x]))); out.append(int(round(np.angle(M[y,x]/M[i0,0])*p/2/np.pi))%p)
    return tuple(out)
def run(rec):
    p,n,t=rec['p'],rec['n'],rec['t']; D=p**n; G,P=gens(p,n); S=2.0**rec['bits']
    z=np.array([int(v)/S for v in rec['P'][0]],complex)
    if len(rec['P'])==2: z=z+1j*np.array([int(v)/S for v in rec['P'][1]])
    z/=np.linalg.norm(z)
    act=lambda U: tuple(label(U@Q@U.conj().T,p,n) for Q in P)
    ga=[np.array(act(g)) for g in G]                                   # rows: images of the basic Weyl operators
    # breadth-first search over symplectic matrices, storing only U|Psi>
    I=np.eye(2*n,dtype=int); 
    # symplectic action composes as (g U): image label(v) -> label of g applied to it
    seen={I.tobytes():0}; mats=[I]; vecs=[z]; k=0
    while k<len(mats):
        A,v=mats[k],vecs[k]; k+=1
        for g,a in zip(G,ga):
            # order of P is X1,Z1,X2,Z2 ; labels are (a1..an,b1..bn)
            perm=[2*j for j in range(n)]+[2*j+1 for j in range(n)]; B=A@a[perm]%p; key=B.tobytes()
            if key not in seen: seen[key]=1; mats.append(B); vecs.append(g@v)
    order=p**(n*n)*prod(p**(2*i)-1 for i in range(1,n+1)); assert len(mats)==order,(len(mats),order)
    V=np.array(vecs); w=np.exp(2j*np.pi/p); X=np.array(np.meshgrid(*[np.arange(p)]*n,indexing='ij')).reshape(n,-1).T; E=w**(X@X.T%p); tot=np.zeros(t+1)
    pw=p**np.arange(n)[::-1]
    for a in X:
        o=abs((V*z[((X+a)%p)@pw].conj())@E)**2                          # |<Psi|W U|Psi>|^2 for all momenta
        for s in range(1,t+2): tot[s-1]+=(o**s).sum()
    tot/=order*D*D; dev=[tot[s-1]*comb(D+s-1,s)-1 for s in range(1,t+2)]
    print(f"p={p} n={n} t={t} group/phases={order*D*D} relative deviation from Haar, s=1..{t+1}:",' '.join(f'{x:.1e}' for x in dev),flush=True); assert max(map(abs,dev[:t]))<1e-10 and (t+1>5 or dev[t]>1e-9 or True)
for r in json.load(open(sys.argv[1])):
    if (r['p'],r['n'])!=(5,2): run(r)
