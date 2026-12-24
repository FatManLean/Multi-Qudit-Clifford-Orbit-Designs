#!/usr/bin/env python3
"""d = 2q with q an odd prime (Section 6 of Every-n.pdf).  Exact rational arithmetic, every square root rounded up.

Checks E'(q, n) < 1 for the split argument: the two Schmidt-spectrum equations (h4, h6) form one block with radius
r_S = kS sqrt(2); the m_O other equations form the other with radius r_O = kO sqrt(M), M >= m_O.

  python3 -B two_q.py uniform n q0 kO kS     every prime q >= q0, with M = (2q + 1)/3 (count of Section 6)
  python3 -B two_q.py single  n q  kO kS     one prime q, with M = (diagonal S3 orbits on T(q)) - 3
  python3 -B two_q.py crude   n q0 kO kS     every q >= q0 and every larger n, Schmidt blocks by Lemma 9 only, M = (2q + 1)/3
"""
import sys, itertools, time
from fractions import Fraction as Q
from math import factorial
from threshold import VAR, MEAN, root
import schmidt_sym as SS
DEG={'O':6,'S4':4,'S6':6}
def cls(b): return ('O',) if b=='O' else ('S4','S6')
def schmidt_exact(n,x=None,x0=None):
    """bounds U_var[k], U_mean2[k] for the Schmidt-only blocks: at x = D_B exactly, or for all x >= x0"""
    b=SS.blocks(2**n,6); U={k:[Q(0),Q(0)] for k in range(1,7)}
    def ratio(P,D):
        if x is not None: return Q(sum(c*x**i for i,c in enumerate(P)),sum(c*x**i for i,c in enumerate(D)))
        d=len(D)-1; assert len(P)-1<=d and D[-1]>0
        num=sum(max(c,0)*Q(x0)**(i-d) for i,c in enumerate(P))
        den=D[-1]-sum(abs(c)*Q(x0)**(i-d) for i,c in enumerate(D[:-1])); assert den>0
        return num/den
    for (a,i,j),(V,M,D) in b.items():
        k=i+j; w=Q(factorial(i)*factorial(j),factorial(k))
        U[k][0]+=w*ratio(V,D)
        if k>=2: U[k][1]+=w*ratio(SS.pmul_(M,M),D)
    return U
def Ebound(n,q,M,kO,kS,US=None,uniform=False):
    """upper bound for E'.  US: exact Schmidt-only bounds, or None for the crude Lemma 9 bound.
    In uniform mode also asserts that every other term decreases in q: it is C M^A eps^(2B) with M = (2q+1)/3, where M/q
    decreases and eps^2 = 1/(2D) is a constant times q^(-n), so A <= B n suffices."""
    D=(2*q)**n; e2=Q(1,min(2*D,q**(2*n)-1)); s2=Q(1,4**n-1)
    if uniform: assert 2*D<=q**(2*n)-1    # so eps^2 = 1/(2D) for every larger q
    r2={'O':kO*kO*M,'S':2*kS*kS}; cnt={'O':M,'S4':1,'S6':1}
    tot=root(1/(kO*kO)+1/(kS*kS))
    for k in range(1,7):
        for X in ('O','S'):
            for Y in itertools.product(('O','S'),repeat=k):
                rad=Q(1)
                for y in Y: rad*=r2[y]
                rad/=r2[X]
                if X=='S' and all(y=='S' for y in Y) and US is not None:
                    tot+=root(US[k][0]*rad)+root(US[k][1]*rad); continue
                V=Q(0); M2=Q(0)
                for c in itertools.product(cls(X),*[cls(y) for y in Y]):
                    l=tuple(DEG[t] for t in c)
                    if l[0]<k: continue
                    j=sum(t!='O' for t in c); iS=2*j-2 if j else 0; iO=2*k-iS; N=1
                    for t in c: N*=cnt[t]
                    V+=N*VAR[l]*e2**(iO//2)*s2**(iS//2)
                    oL=sum(y=='O' for y in Y); oX=int(X=='O'); o=oL+oX
                    if uniform:   # term^2 ~ M^A eps^(2B)
                        A,B=o+oL-oX,iO//2
                        assert A<=B*n, ("not decreasing",X,Y,c)
                    if k>=2:
                        iS1=max(0,j-2); iO1=k-1-iS1
                        M2+=MEAN[l]*e2**iO1*s2**iS1
                        if uniform:
                            A,B=oL-oX,iO1
                            assert A<=B*n, ("mean not decreasing",X,Y,c)
                tot+=root(V*rad)+root(M2*rad)
    rmax=max(r2.values())
    if uniform:
        assert D>=rmax                    # then 2D - r^2 >= D for every larger q, and 4D/(2D-r^2)^2 <= 4/D
        tot+=Q(4,D)
    else:
        assert 2*D>rmax; tot+=Q(4*D)/(2*D-rmax)**2
    return tot
def is_prime(q): return q>1 and all(q%p for p in range(2,int(q**.5)+1))
def diag_orbits(q):
    from verify import family, shifted, PERM
    F=family(q); left=set(F); orb=0
    for T in F:
        if T in left:
            orb+=1
            for p in PERM: left.discard(shifted(q,[(w[p[0]],w[p[1]],w[p[2]],w[3+p[0]],w[3+p[1]],w[3+p[2]]) for w in T]))
    return orb
if __name__=="__main__":
    if not __debug__: raise SystemExit('assertions must be enabled')
    mode=sys.argv[1]; n=int(sys.argv[2]); q=int(sys.argv[3]); kO=Q(sys.argv[4]); kS=Q(sys.argv[5]); t=time.time()
    assert n>=2 and q>=5 and is_prime(q)
    if mode=='uniform':
        US=schmidt_exact(n,x0=q**n); e=Ebound(n,q,Q(2*q+1,3),kO,kS,US,uniform=True)
        print(f"n={n}, every prime q >= {q}: E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}   ({time.time()-t:.0f}s)")
    elif mode=='single':
        m=diag_orbits(q)-1; US=schmidt_exact(n,x=q**n); e=Ebound(n,q,m-2,kO,kS,US)
        print(f"n={n}, q={q}: m <= {m}, m_O <= {m-2}, E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}   ({time.time()-t:.0f}s)")
    elif mode=='crude':
        e=Ebound(n,q,Q(2*q+1,3),kO,kS,None,uniform=True)
        print(f"n >= {n}, every prime q >= {q}, crude Schmidt blocks: E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}")
    sys.exit(0 if e<1 else 1)
