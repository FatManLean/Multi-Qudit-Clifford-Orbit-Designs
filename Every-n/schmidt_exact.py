#!/usr/bin/env python3
"""Exact moments of the Schmidt-only blocks for d = 2q.  Standard library only.

g is a standard Gaussian in R^{2D}; as a complex D_A x D_B matrix G it has E|G_ij|^2 = 2, and rho = G G^+.
The two Schmidt forms are h4 = c4 (p2 + a p1^2) and h6 = c6 (p3 + b p2 p1 + c p1^3), p_k = tr rho^k, harmonic and
normalized by E h^2 = 1.  Moving g along V_s = grad h_s / l_s multiplies G by Z = 1 + sum z_s psi_s(rho), which commutes
with rho, so h_a(g + V z) = h_a(rho Z^2) is an explicit polynomial in z whose coefficients are polynomials in power sums.
Their means and variances are computed exactly from the Wick recursion for Wishart moments."""
import sys
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial, isqrt
sys.setrecursionlimit(100000)

def make_moments(DA,DB):
    """E p_mu for G with E|G_ij|^2 = 2 (exact integers)"""
    @lru_cache(None)
    def m(mu):                       # standard normalization E|G|^2 = 1, mu sorted descending
        if not mu: return 1
        k=mu[0]; nu=mu[1:]; s=0
        def P(a,b,rest):             # E[ P^B_a P^A_b p_rest ] with P^B_0 = DB, P^A_0 = DA
            f=1; parts=list(rest)
            if a==0: f*=DB
            else: parts.append(a)
            if b==0: f*=DA
            else: parts.append(b)
            return f*m(tuple(sorted(parts,reverse=True)))
        for i in range(1,k+1): s+=P(i-1,k-i,nu)
        for j,mm in enumerate(nu):
            s+=mm*m(tuple(sorted(nu[:j]+nu[j+1:]+(k+mm-1,),reverse=True)))
        return s
    return lambda mu: m(tuple(sorted(mu,reverse=True)))*2**sum(mu)

# polynomials in power sums: dict {partition (sorted desc tuple): Fraction}
def pmul(A,B):
    C={}
    for a,x in A.items():
        for b,y in B.items():
            k=tuple(sorted(a+b,reverse=True)); C[k]=C.get(k,0)+x*y
    return {k:v for k,v in C.items() if v}
def padd(A,B,s=1):
    C=dict(A)
    for k,v in B.items(): C[k]=C.get(k,0)+s*v
    return {k:v for k,v in C.items() if v}
def pscale(A,s): return {k:v*s for k,v in A.items()} if s else {}
def pexp(A,E): return sum(v*E(k) for k,v in A.items())
ONE={():Q(1)}
def p(k): return {(k,):Q(1)}

# univariate in lambda with power-sum-polynomial coefficients: list index = power of lambda
def umul(U,V):
    W=[{} for _ in range(len(U)+len(V)-1)]
    for i,a in enumerate(U):
        for j,b in enumerate(V): W[i+j]=padd(W[i+j],pmul(a,b))
    return W
def usum(U,k):
    """sum_i lambda_i^k U(lambda_i) as a power-sum polynomial"""
    out={}
    for j,a in enumerate(U):
        out=padd(out,pmul(a,p(k+j)) if k+j>0 else pscale(a,'DA'))
    return out

class Setup:
    def __init__(s,DA,DB):
        s.DA,s.DB=DA,DB; s.E=make_moments(DA,DB)
        E=s.E
        # harmonic coefficients: h4 orthogonal to p1;  h6 orthogonal to p1^2 and p2
        a=-Q(E((2,1)),E((1,1,1))); s.h4={(2,):Q(1),(1,1):a}
        M=[[E((2,1,1,1)),E((1,1,1,1,1))],[E((2,2,1)),E((2,1,1,1))]]; r=[-E((3,1,1)),-E((3,2))]
        det=M[0][0]*M[1][1]-M[0][1]*M[1][0]
        b=Q(r[0]*M[1][1]-M[0][1]*r[1],det); c=Q(M[0][0]*r[1]-M[1][0]*r[0],det)
        s.h6={(3,):Q(1),(2,1):b,(1,1,1):c}
        for h,tests in ((s.h4,[(1,)]),(s.h6,[(1,),(1,1),(2,)])):
            for t in tests: assert pexp(pmul(h,{t:Q(1)}),E)==0, "not harmonic"
        s.n4=pexp(pmul(s.h4,s.h4),E); s.n6=pexp(pmul(s.h6,s.h6),E)   # c^2 = 1/n
    def deriv(s,h):
        """matrix derivative f'(lambda) of a power-sum polynomial, as univariate list"""
        U=[]
        for mu,v in h.items():
            for i,k in enumerate(mu):
                rest=mu[:i]+mu[i+1:]; coef={tuple(rest):v*k}
                while len(U)<k: U.append({})
                U[k-1]=padd(U[k-1],coef)
        return U
    def expand(s,a,K=6):
        """coefficients of z4^i z6^j (i+j<=K) of h_a(rho Z^2), unnormalized h's and psi_s = (2/l_s) h_s'"""
        psi={4:[pscale(x,Q(2,4)) for x in s.deriv(s.h4)],6:[pscale(x,Q(2,6)) for x in s.deriv(s.h6)]}
        # powers psi4^i psi6^j
        pw={(0,0):[ONE]}
        for t in range(1,K+1):
            for i in range(t+1):
                j=t-i; pw[(i,j)]=umul(pw[(i-1,j)],psi[4]) if i else umul(pw[(i,j-1)],psi[6])
        def pnew(k):
            out={}
            for (i,j),U in pw.items():
                t=i+j
                if t>2*k: continue
                c=comb(2*k,t)*comb(t,i); out[(i,j)]=pscale(usum(U,k),c)
            return out
        h=s.h4 if a==4 else s.h6; res={}
        cache={k:pnew(k) for k in (1,2,3)}
        for mu,v in h.items():
            acc={(0,0):{():v}}
            for k in mu:
                nxt={}
                for (i1,j1),A in acc.items():
                    for (i2,j2),B in cache[k].items():
                        if i1+i2+j1+j2>K: continue
                        key=(i1+i2,j1+j2); nxt[key]=padd(nxt.get(key,{}),pmul(A,B))
                acc=nxt
            for key,A in acc.items(): res[key]=padd(res.get(key,{}),A)
        return res
def DAsub(A,DA):
    """replace the placeholder 'DA' scale (from sum_i lambda_i^0) by the number DA"""
    return A
def blocks(DA,DB,K=6):
    """returns for k=1..K: (variance sum, squared-mean sum) of the Schmidt-only block of A_k (Frobenius, ordered indices),
    with the identity removed for k = 1.  Exact Fractions."""
    S=Setup(DA,DB); E=S.E; c2={4:1/Q(S.n4),6:1/Q(S.n6)}
    out={k:[Q(0),Q(0)] for k in range(1,K+1)}
    for a in (4,6):
        ex=S.expand(a,K)
        for (i,j),A in ex.items():
            k=i+j
            if k==0 or k>K: continue
            w=Q(factorial(i)*factorial(j),factorial(k))*c2[a]*c2[4]**i*c2[6]**j
            mean=pexp(A,E); sq=pexp(pmul(A,A),E)
            var=sq-mean*mean
            mean_n=mean*mean*w
            if k==1:   # E A_1 = I:  mean of the normalized entry should be delta
                val=mean*mean*w; tgt=1 if (a==4 and i==1) or (a==6 and j==1) else 0
                assert val==tgt, (a,i,j,val)
                mean_n=0
            out[k][0]+=var*w; out[k][1]+=mean_n
    return out
if __name__=="__main__":
    n=int(sys.argv[1]); q=int(sys.argv[2])
    import time; t=time.time()
    b=blocks(2**n,q**n)
    for k,(v,m2) in b.items(): print(k, f"sqrt var {float(v)**.5:.3e}  |mean| {float(m2)**.5:.3e}")
    print(f"{time.time()-t:.1f}s")
