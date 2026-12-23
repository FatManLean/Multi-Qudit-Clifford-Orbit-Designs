#!/usr/bin/env python3
"""Schmidt-only blocks for d = 2q as exact functions of x = D_B = q^n, with D_A = 2^n fixed.
Coefficients are integer polynomials in x (lists, index = power).  Standard library only.
For each (a; i, j) with k = i + j <= K it returns integer polynomials Var(x), Mean(x), Den(x) such that the normalized
block entry A_{a; 4^i 6^j} has variance Var/Den and mean^2 Mean^2/Den, with ordered-index weight i! j! / k!."""
import sys
from math import comb, factorial
from functools import lru_cache
sys.setrecursionlimit(100000)
def padd_(a,b):
    if len(a)<len(b): a,b=b,a
    r=list(a)
    for i,v in enumerate(b): r[i]+=v
    while len(r)>1 and r[-1]==0: r.pop()
    return r
def pmul_(a,b):
    r=[0]*(len(a)+len(b)-1)
    for i,u in enumerate(a):
        if u:
            for j,v in enumerate(b): r[i+j]+=u*v
    return r
def pscl(a,s): return [v*s for v in a]
ZERO=[0]; ONEP=[1]; X=[0,1]
def make_moments(DA):
    @lru_cache(None)
    def m(mu):
        if not mu: return (1,)
        k=mu[0]; nu=mu[1:]; s=[0]
        def P(a,b,rest):
            f=[1]; parts=list(rest)
            if a==0: f=X
            else: parts.append(a)
            if b==0: f=pscl(f,DA)
            else: parts.append(b)
            return pmul_(f,list(m(tuple(sorted(parts,reverse=True)))))
        for i in range(1,k+1): s=padd_(s,P(i-1,k-i,nu))
        for j,mm in enumerate(nu): s=padd_(s,pscl(list(m(tuple(sorted(nu[:j]+nu[j+1:]+(k+mm-1,),reverse=True)))),mm))
        return tuple(s)
    return lambda mu: pscl(list(m(tuple(sorted(mu,reverse=True)))),2**sum(mu))
# power-sum polynomials with x-polynomial coefficients
def Pmul(A,B):
    C={}
    for a,x in A.items():
        for b,y in B.items():
            k=tuple(sorted(a+b,reverse=True)); C[k]=padd_(C.get(k,ZERO),pmul_(x,y))
    return {k:v for k,v in C.items() if any(v)}
def Padd(A,B):
    C=dict(A)
    for k,v in B.items(): C[k]=padd_(C.get(k,ZERO),v)
    return {k:v for k,v in C.items() if any(v)}
def Pscl(A,s): return {k:pscl(v,s) for k,v in A.items()}
def Pexp(A,E):
    s=ZERO
    for k,v in A.items(): s=padd_(s,pmul_(v,E(k)))
    return s
def umul(U,V):
    W=[{} for _ in range(len(U)+len(V)-1)]
    for i,a in enumerate(U):
        for j,b in enumerate(V): W[i+j]=Padd(W[i+j],Pmul(a,b))
    return W
def usum(U,k):
    out={}
    for j,a in enumerate(U): out=Padd(out,Pmul(a,{(k+j,):ONEP}))
    return out
def deriv(h):
    U=[]
    for mu,v in h.items():
        for i,k in enumerate(mu):
            while len(U)<k: U.append({})
            U[k-1]=Padd(U[k-1],{tuple(mu[:i]+mu[i+1:]):pscl(v,k)})
    return U
class Sym:
    def __init__(s,DA):
        s.DA=DA; E=s.E=make_moments(DA)
        s.h4={(2,):E((1,1,1)),(1,1):pscl(E((2,1)),-1)}
        M00,M01,M10,M11=E((2,1,1,1)),E((1,1,1,1,1)),E((2,2,1)),E((2,1,1,1))
        det=padd_(pmul_(M00,M11),pscl(pmul_(M01,M10),-1))
        b=pscl(padd_(pmul_(E((3,1,1)),M11),pscl(pmul_(M01,E((3,2))),-1)),-1)
        c=pscl(padd_(pmul_(M00,E((3,2))),pscl(pmul_(M10,E((3,1,1))),-1)),-1)
        s.h6={(3,):det,(2,1):b,(1,1,1):c}
        for h,tests in ((s.h4,[(1,)]),(s.h6,[(1,),(1,1),(2,)])):
            for t in tests: assert not any(Pexp(Pmul(h,{t:ONEP}),E)), "not harmonic"
        s.N={4:Pexp(Pmul(s.h4,s.h4),E),6:Pexp(Pmul(s.h6,s.h6),E)}
    def expand(s,a,K):
        psi={4:deriv(s.h4),6:deriv(s.h6)}          # tilde psi = h'; true psi = (2/l) h'/sqrt(N)
        pw={(0,0):[{():ONEP}]}
        for t in range(1,K+1):
            for i in range(t+1):
                j=t-i; pw[(i,j)]=umul(pw[(i-1,j)],psi[4]) if i else umul(pw[(i,j-1)],psi[6])
        def pnew(k):
            return {(i,j):Pscl(usum(U,k),comb(2*k,i+j)*comb(i+j,i)) for (i,j),U in pw.items() if i+j<=2*k}
        h=s.h4 if a==4 else s.h6; cache={k:pnew(k) for k in (1,2,3)}; res={}
        for mu,v in h.items():
            acc={(0,0):{():v}}
            for k in mu:
                nxt={}
                for (i1,j1),A in acc.items():
                    for (i2,j2),B in cache[k].items():
                        if i1+i2+j1+j2>K: continue
                        key=(i1+i2,j1+j2); nxt[key]=Padd(nxt.get(key,{}),Pmul(A,B))
                acc=nxt
            for key,A in acc.items(): res[key]=Padd(res.get(key,{}),A)
        return res
def blocks(DA,K):
    """{(a,i,j): (Var, Mean, Den)} integer polynomials in x"""
    S=Sym(DA); E=S.E; out={}
    for a in (4,6):
        for (i,j),A in S.expand(a,K).items():
            k=i+j
            if k==0 or k>K: continue
            mean=Pexp(A,E); sq=Pexp(Pmul(A,A),E); var=padd_(sq,pscl(pmul_(mean,mean),-1))
            den=pscl(S.N[a],4**i*9**j)
            for _ in range(i): den=pmul_(den,S.N[4])
            for _ in range(j): den=pmul_(den,S.N[6])
            if k==1:   # normalized mean must be the identity: mean^2 = den on the diagonal, 0 off it
                diag=(a==4 and i==1) or (a==6 and j==1)
                assert padd_(pmul_(mean,mean),pscl(den,-1) if diag else ZERO)==ZERO or (not diag and not any(mean)), (a,i,j)
            out[(a,i,j)]=(var,mean,den)
    return out
if __name__=="__main__":
    import time
    n,K=int(sys.argv[1]),int(sys.argv[2]); t=time.time(); b=blocks(2**n,K)
    print(f"n={n} K={K}: {len(b)} entries, {time.time()-t:.0f}s, max degree {max(len(v[2]) for v in b.values())-1}")
    # spot check against the numeric module at one q
    from fractions import Fraction as Q
    import schmidt_exact as N
    q=int(sys.argv[3]) if len(sys.argv)>3 else 11; x=q**n
    ev=lambda p: sum(c*x**i for i,c in enumerate(p))
    num=N.blocks(2**n,x,K)
    for k in range(1,K+1):
        v=sum(Q(factorial(i)*factorial(j),factorial(k))*Q(ev(V),ev(D)) for (a,i,j),(V,M,D) in b.items() if i+j==k)
        print(k, "symbolic", float(v)**.5, "numeric", float(num[k][0])**.5)
