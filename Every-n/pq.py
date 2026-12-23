#!/usr/bin/env python3
"""d = p q with p < q primes, p odd (Section 7 of Every-n.pdf).  Exact rational arithmetic, every square root rounded up.

Classes: S = invariant harmonic forms that are also invariant under (Clifford group of Z_p^n) x U(B): one quartic and at most
o(p) - 2 sextics.  O = the other invariant harmonic forms (all sextics), at most Omega(p,q) - 2 of them.  Inner vertices:
R_S = p^(2n) - 1 for class S (the flattening lemma of Section 3), R' = min(q^(2n) - 1, 2D, [p = 3: (3^n - 1) q^n]) for
class O (Section 7).  The counts come from the lemma on fixed tests (Section 6) and Burnside's lemma.

  python3 -B pq.py uniform p n q0 kO kS     every prime q >= q0 (q > p), with q -> worst residue mod 3 in the count
  python3 -B pq.py single  p n q  kO kS     one prime q, exact count
  python3 -B pq.py joint   P n kO kS        every prime p >= P (P >= 5) and every prime q > p
"""
import sys, itertools, time
from fractions import Fraction as Q
from threshold import VAR, MEAN, root
DEG={'O':6,'S4':4,'S6':6}
SIZE={0:1,1:3,2:2}                       # sizes of the classes identity, transposition, 3-cycle in S3
SMALL={2:{(0,0):6,(1,1):2,(2,2):3},       # fixed tests for p = 2, 3 (fixcount.py); pairs not listed fix nothing
       3:{(0,0):8,(0,2):2,(2,0):2,(1,1):4,(2,2):5}}
def is_prime(x): return x>1 and all(x%f for f in range(2,int(x**.5)+1))
def fixed(p,chi=None):
    """lemma on fixed tests: number fixed by (s,t), by cycle types 0 = identity, 1 = transposition, 2 = 3-cycle;
    chi = 1 if p = 1 mod 3 and -1 otherwise"""
    if p in SMALL: return SMALL[p]
    if chi is None: chi=1 if p%3==1 else -1
    F={(0,0):2*p+2,(1,1):4,(2,2):p+2+chi,(0,2):2+2*chi,(2,0):2+2*chi}
    return {k:v for k,v in F.items() if v}
def Omega(Fp,Fq):
    """orbits of S3 x S3 on pairs of tests (Burnside)"""
    return Q(sum(SIZE[a]*SIZE[b]*Fp[a,b]*Fq.get((a,b),0) for (a,b) in Fp),36)
def o_diag(p):
    F=fixed(p); return Q(F[0,0]+3*F[1,1]+2*F[2,2],6)
def cls(b): return ('O',) if b=='O' else ('S4','S6')
def Rprime(p,q,n):
    r=min(q**(2*n)-1,2*(p*q)**n)
    if p==3: r=min(r,(3**n-1)*q**n)
    return r
def Ebound(p,q,n,M,S6,kO,kS,RS=None,RO=None,mono=None):
    """the bound E' of Section 7.  mono = 'q': also assert that every term decreases in q for fixed p; 'pq': in p and q."""
    D=(p*q)**n; RS=RS if RS is not None else p**(2*n)-1; RO=RO if RO is not None else Rprime(p,q,n)
    e2=Q(1,RO); s2=Q(1,RS); cnt={'O':M,'S4':1,'S6':S6}; nS=1+S6
    r2={'O':kO*kO*M,'S':kS*kS*nS}
    tot=root(1/(kO*kO)+1/(kS*kS))
    for k in range(1,7):
        for X in ('O','S'):
            for Y in itertools.product(('O','S'),repeat=k):
                rad=Q(1)
                for y in Y: rad*=r2[y]
                rad/=r2[X]
                oL=sum(y=='O' for y in Y); sL=k-oL; oX=int(X=='O'); sX=1-oX
                V=Q(0); M2=Q(0)
                for c in itertools.product(cls(X),*[cls(y) for y in Y]):
                    l=tuple(DEG[t] for t in c)
                    if l[0]<k: continue
                    j=sum(t!='O' for t in c); iS=2*j-2 if j else 0; iO=2*k-iS; N=1
                    for t in c: N*=cnt[t]
                    V+=N*VAR[l]*e2**(iO//2)*s2**(iS//2)
                    s6=sum(t=='S6' for t in c)
                    if mono:   # term^2 = C M^(2 oL) S6^s6 nS^(sL - sX) RO^(-iO/2) RS^(-iS/2)
                        assert 2*oL<=n*(iO//2), ("q",X,Y,c)
                        if mono=='pq': assert 2*oL+s6+sL-sX<=n*(iO//2)+2*n*(iS//2), ("p",X,Y,c)
                    if k>=2:
                        iS1=max(0,j-2); iO1=k-1-iS1
                        M2+=MEAN[l]*e2**iO1*s2**iS1
                        if mono:   # mean^2 = C M^(oL - oX) nS^(sL - sX) RO^(-iO1) RS^(-iS1)
                            assert oL-oX<=n*iO1, ("q mean",X,Y,c)
                            if mono=='pq': assert (oL-oX)+(sL-sX)<=n*iO1+2*n*iS1, ("p mean",X,Y,c)
                tot+=root(V*rad)+root(M2*rad)
    rmax=max(r2.values())
    if mono:
        assert D>=rmax; tot+=Q(4,D)       # 2D - r^2 >= D, and D/r^2 grows
    else:
        assert 2*D>rmax; tot+=Q(4*D)/(2*D-rmax)**2
    return tot
if __name__=="__main__":
    if not __debug__: raise SystemExit('assertions must be enabled')
    mode=sys.argv[1]; t=time.time()
    if mode in ('uniform','single'):
        p,n,q=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); kO,kS=Q(sys.argv[5]),Q(sys.argv[6])
        assert is_prime(p) and p%2 and is_prime(q) and q>p and n>=2
        S6=o_diag(p)-2
        if mode=='uniform':
            M=Omega(fixed(p),fixed(q,1))-2          # chi = 1 is the larger count; M/q decreases
            e=Ebound(p,q,n,M,S6,kO,kS,mono='q')
            print(f"p={p} n={n}, every prime q >= {q}: M={float(M):.2f} E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}  ({time.time()-t:.0f}s)")
        else:
            M=Omega(fixed(p),fixed(q))-2
            e=Ebound(p,q,n,M,S6,kO,kS)
            print(f"p={p} q={q} n={n}: M={M} E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}  ({time.time()-t:.0f}s)")
    elif mode=='joint':
        P,n=int(sys.argv[2]),int(sys.argv[3]); kO,kS=Q(sys.argv[4]),Q(sys.argv[5]); assert P>=5
        p,q=P,P+2       # real lower bounds; M, S6, 1+S6 are replaced by multiples of pq, p, p that bound them from here on
        M=Q(8*p*q+16*(p+q)+176,36); S6=Q(4*p+8,6)
        e=Ebound(p,q,n,M,S6,kO,kS,RS=p**(2*n)-1,RO=(p*q)**n-1,mono='pq')
        print(f"n={n}, every prime p >= {P} and every prime q > p: E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}  ({time.time()-t:.0f}s)")
    sys.exit(0 if e<1 else 1)
