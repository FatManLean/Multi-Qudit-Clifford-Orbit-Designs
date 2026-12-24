"""Second evaluation of the bound E' of Section 7, written separately from pq.py and threshold.py: pairing counts by a recursion
on slot counts, class sums grouped by the number of class S inputs, 25-digit floating point.  Run directly, it scans prime pairs
and compares E' at each pair with the value claimed for the whole range.  Only the equation counts come from pq.py.
  python3 -B bound2.py        (about 2 minutes, needs mpmath)"""
import os, sys
from functools import lru_cache
from math import comb, factorial
from mpmath import mp, mpf, sqrt
mp.dps=25
@lru_cache(None)
def pm(u):                       # perfect matchings with no pair inside a vertex
    u=tuple(sorted((x for x in u if x),reverse=True))
    if not u: return 1
    if sum(u)%2: return 0
    if u[0]>sum(u[1:]): return 0
    r=0; rest=list(u[1:])
    for i,x in enumerate(rest):  # match one slot of the largest vertex to a slot of vertex i
        v=rest[:]; v[i]-=1; r+=x*pm(tuple([u[0]-1]+v))
    return r
def Eprime(p,q,n,mO,s6,kO,kS):
    D=mpf(p*q)**n; RS=mpf(p)**(2*n)-1; RO=min(mpf(q)**(2*n)-1,2*D)
    if p==3: RO=min(RO,(mpf(3)**n-1)*mpf(q)**n)
    mO=mpf(mO.numerator)/mO.denominator; s6=mpf(s6.numerator)/s6.denominator
    r={'O':kO*sqrt(mO),'S':kS*sqrt(1+s6)}
    sub={'O':[(6,mO)],'S':[(4,mpf(1)),(6,s6)]}
    tot=sqrt(1/mpf(kO)**2+1/mpf(kS)**2)
    for k in range(1,7):
        for X in 'OS':
            for a in range(k+1):               # a of the k inputs in class S
                Y='S'*a+'O'*(k-a); mult=comb(k,a)
                var=mpf(0); mean=mpf(0)
                for (l0,c0) in sub[X]:
                    if l0<k: continue
                    for t in range(a+1):       # t of the S inputs are quartics
                        ls=[4]*t+[6]*(k-t); w=comb(a,t)
                        cnt=c0*(s6**(a-t))*(mO**(k-a))
                        u=tuple([l0-k]+[l-1 for l in ls]); g=mpf(comb(l0,k))**2/factorial(l0)
                        for l in ls: g/=factorial(l)
                        nS=a+(X=='S')
                        Sin=2*nS-2 if nS else 0; Oin=2*k-Sin
                        P1=pm(u); var+=w*cnt*g*(pm(u+u)-P1*P1)*RS**(-mpf(Sin)/2)*RO**(-mpf(Oin)/2)
                        if k>1:
                            Si=max(0,nS-2); mean+=w*g*P1*P1*RS**(-Si)*RO**(-(k-1-Si))
                rr=1/r[X]
                for y in Y: rr*=r[y]
                tot+=mult*rr*(sqrt(var)+sqrt(mean))
    m=max(r['O'],r['S'])**2
    if 2*D<=m: return mpf('inf')
    return tot+4*D/(2*D-m)**2
if __name__=='__main__':
    sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
    import pq as P
    from fractions import Fraction as Q
    pr=[x for x in range(3,260) if P.is_prime(x)]+[997,9973,99991]
    def e(p,q,n,a,b):
        M=P.Omega(P.fixed(p),P.fixed(q))-2; s=P.o_diag(p)-2
        return float(Eprime(p,q,n,Q(M),Q(s),a,b))
    def scan(name,ps,qf,n,a,b,bound):
        w=0;c=0;arg=None;badn=0
        for p in ps:
            for q in pr:
                if q<=p or not qf(q): continue
                v=e(p,q,n,a,b); c+=1
                if v>w: w=v;arg=(p,q)
                if v>bound: print("  ABOVE",p,q,v)
                if e(p,q,n+1,a,b)>v or e(p,q,n+2,a,b)>e(p,q,n+1,a,b): badn+=1
        print(f"{name}: {c} pairs, largest E' {w:.4f} at {arg}, claimed <= {bound}, not decreasing in n: {badn}",flush=True)
    scan("p=3 n=7",[3],lambda q:True,7,3.5,4,0.882)
    scan("p=5 n=6",[5],lambda q:True,6,10,10,0.285)
    scan("p=5 n=5 q>=11",[5],lambda q:q>=11,5,4,4,0.740)
    scan("p=7 n=5",[7],lambda q:True,5,8,10,0.357)
    scan("p=7 n=4 q>=59",[7],lambda q:q>=59,4,3.5,3,0.996)
    scan("p=11 n=4",[11],lambda q:True,4,3.5,6,0.822)
    scan("p>=13 n=4",[p for p in pr if 13<=p<=250],lambda q:True,4,3,6,0.793)
    scan("p>=79 n=3",[p for p in pr if 79<=p<=250],lambda q:True,3,2.5,10,0.984)
