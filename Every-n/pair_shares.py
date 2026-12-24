"""Exact shares for the bound of Section 10 of Every-n.pdf: how much of each invariant harmonic form sits in the sector of order s on
one input-output pair, and in the order-2 sector on a second pair at the same time.  Any d = c_A c_B with coprime factors, any n.

For two tests the inner product of r_T and r_T' projected with P_{|t1} on pair 1 and P_{|t2} on pair 2 is, per particle,
(t1 t2/d^2) #{(e,e') : equal copy 3, and for k = 1,2: B_k-A_k = B'_k-A'_k in (d/t_k)Z, A_k = A'_k mod t_k}.
It factorises over particles and over the coprime parts of d.  Integer arithmetic; largest shares are certified by an exact
positive-definiteness test, traces are exact rationals."""
import numpy as np, scipy.sparse as sp
from fractions import Fraction as Fr
from math import gcd
from refined_parts import Split, divisors, mobius, order_count, nullspace, quad, independent, lam_up, quartics_multi
def _tables(part,t2s):
    c=part.c; F=[np.array(sorted(T)) for T in part.F]; out={}
    for t1 in part.divs:
        for t2 in t2s:
            keys=[]; own=[]
            for u,T in enumerate(F):
                A=T[:,:3]; Dl=(T[:,3:]-T[:,:3])%c; ok=(Dl[:,0]%(c//t1)==0)&(Dl[:,1]%(c//t2)==0); A=A[ok]; Dl=Dl[ok]; k=A[:,2]
                for x in (Dl[:,2],Dl[:,0],Dl[:,1],A[:,0]%t1,A[:,1]%t2): k=k*c+x
                keys.append(k); own.append(np.full(len(k),u))
            k=np.concatenate(keys); o=np.concatenate(own); uq,inv=np.unique(k,return_inverse=True)
            M=sp.csr_matrix((np.ones(len(k),dtype=np.int64),(o,inv)),shape=(len(F),len(uq))); out[t1,t2]=(M@M.T).toarray()
    return out
def gram2(S,n,s2):
    """s -> integer matrix 1296 d^(2n) <P_s(pair 1) P_{s2}(pair 2) Y_a, Y_b>; s2 prime"""
    A,B=S.A,S.B; TA=_tables(A,sorted({gcd(t,A.c) for t in (1,s2)})); TB=_tables(B,sorted({gcd(t,B.c) for t in (1,s2)})); K=len(S.allr); P={}
    UA=[A.g[a] for a,b in S.allr]; UB=[B.g[b] for a,b in S.allr]
    for t1 in S.divs:
        for t2 in (1,s2):
            X=TA[gcd(t1,A.c),gcd(t2,A.c)]; Y=TB[gcd(t1,B.c),gcd(t2,B.c)]; M=[[0]*K for _ in range(K)]
            for a in range(K):
                for b in range(a,K):
                    u,cn=np.unique(X[np.ix_(UA[a],UA[b])]*Y[np.ix_(UB[a],UB[b])],return_counts=True)
                    M[a][b]=M[b][a]=(t1*t2)**n*sum(int(x)**n*int(m) for x,m in zip(u,cn))
            P[t1,t2]=M
    return {s:[[sum(mobius(s//t)*(P[t,s2][a][b]-P[t,1][a][b]) for t in S.divs if s%t==0) for b in range(K)] for a in range(K)] for s in S.divs}
def _inverse(G):
    n=len(G); M=[[Fr(x) for x in r]+[Fr(int(i==j)) for j in range(n)] for i,r in enumerate(G)]
    for c in range(n):
        p=next(i for i in range(c,n) if M[i][c]!=0); M[c],M[p]=M[p],M[c]; q=1/M[c][c]; M[c]=[x*q for x in M[c]]
        for i in range(n):
            if i!=c and M[i][c]!=0: f=M[i][c]; M[i]=[x-f*y for x,y in zip(M[i],M[c])]
    return [r[n:] for r in M]
def shares(S,n,s2=2):
    """classes of sextics: A = orthogonal complement of B, B = forms with no weight in the sector s2 (exact kernel).  For each class:
    count and, for kind f (pair 1 in s), p (pair 1 in s, pair 2 in s2), r (pair 1 in s, pairs 2 and 3 not in s2), the exact trace
    and a certified upper bound of the largest eigenvalue over the class."""
    sec=S.gram(n); g2=gram2(S,n,s2); dn=S.d**n; K=len(S.allr); h=K//2
    par=lambda M,sg:[[M[a][b]+sg*M[a][b+h]+sg*M[a+h][b]+M[a+h][b+h] for b in range(h)] for a in range(h)]
    comb=lambda cs,Bs:[[sum(c[j]*Bs[j][i] for j in range(len(Bs))) for i in range(h)] for c in cs]
    out={c:dict(count=0,tr={},mx={}) for c in 'AB'}; tot=[[sum(M[a][b] for M in sec.values()) for b in range(K)] for a in range(K)]
    for sg in (1,-1):
        G=par(tot,sg); low=[a for a in range(h) if S.lower[a] or S.lower[a+h]]
        V=independent(nullspace([G[l] for l in low],h) if low else [[int(i==j) for i in range(h)] for j in range(h)],G)
        if not V: continue
        ker=independent(comb(nullspace(quad(V,par(sec[s2],sg)),len(V)),V),G)
        if ker:
            M=[[sum(v[i]*G[i][k] for i in range(h) if v[i]) for k in range(h)] for v in ker]
            cpl=independent(comb(nullspace([[sum(m[k]*v[k] for k in range(h)) for v in V] for m in M],len(V)),V),G)
        else: cpl=V
        assert len(ker)+len(cpl)==len(V)
        for c,B in (('A',cpl),('B',ker)):
            if not B: continue
            o=out[c]; o['count']+=len(B); Gm=quad(B,G); Gi=_inverse(Gm); scale=[[x*dn for x in r] for r in Gm]; m=len(B); total=[[0]*m for _ in range(m)]
            for s in S.divs:
                f=[[x*dn for x in r] for r in quad(B,par(sec[s],sg))]; p=quad(B,par(g2[s],sg)); w=1 if s==s2 else 2
                total=[[x+y for x,y in zip(a,b)] for a,b in zip(total,p)]
                if s==1: assert all(x==0 for r in f for x in r) and all(x==0 for r in p for x in r); continue
                if c=='B': assert all(x==0 for r in p for x in r) and (s!=s2 or all(x==0 for r in f for x in r))
                for kind,W in (('f',f),('p',p),('r',[[x-w*y for x,y in zip(a,b)] for a,b in zip(f,p)])):
                    t=sum(Gi[i][j]*W[j][i] for i in range(m) for j in range(m))/dn; assert t>=0
                    o['tr'][kind,s]=o['tr'].get((kind,s),Fr(0))+t; o['mx'][kind,s]=max(o['mx'].get((kind,s),Fr(0)),lam_up(W,scale))
            assert total==[[x*dn for x in r] for r in quad(B,par(sec[s2],sg))]     # sum over the first pair gives the one-pair share
    for o in out.values():
        if o['count']: assert sum(o['tr']['f',s] for s in S.divs if s>1)==o['count']
    return {c:o for c,o in out.items() if o['count']}
