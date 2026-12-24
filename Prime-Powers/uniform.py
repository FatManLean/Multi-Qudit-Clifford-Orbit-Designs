import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
"""Uniform statements for d = p^k, all primes p >= p0 (Theorem 1 of Prime-Powers.pdf; exact rational arithmetic).
   python3 -B uniform.py 2,5,13 11,2,5        arguments p0,k,n
For p >= P: one block with all equations, counts <= A p^k (A from the coefficients of the safe count), constant R = p^(2n)(1-P^(-2n)) (charged sectors
are larger for k >= 2 except d = 9, handled by min).  Every term of the one-block bound then decreases in p (n > k).
For p0 <= p < P: the bound E' with blocks, exact safe counts at that p."""
import sys
from fractions import Fraction as Q
from table import *
from traces import g
def isp(m): return m>1 and all(m%q for q in range(2,int(m**.5)+1))
def safe_poly(k):
    """coefficients (low to high) of the total safe count of sextics plus quartics, as a polynomial in p: B(p^k) - 1 - ... ; we use m = sum_i (c_i - 1) + m4"""
    import numpy as np
    from numpy.polynomial import polynomial as Pn
    def gp(i):
        c=[0]*(k+2)
        for b in range(i+1):
            # p^b (1 + (p+1)(p^(i-b)-1)/(p-1) + (k-i) p^(i-b));  (p^j-1)/(p-1) = 1+p+...+p^(j-1)
            t=[0]*(k+2); t[0]+=1
            j=i-b; geo=[1]*j+[0]*(k+2-j); pg=[0]*(k+2)
            for e in range(k+1): pg[e]+=geo[e]; pg[e+1]+=geo[e]
            for e in range(k+2): t[e]+=pg[e]
            t[j]+=k-i
            for e in range(k+2-b): c[e+b]+=t[e]
        return c
    tot=[a-b for a,b in zip(gp(k),gp(0))]; tot[0]-=k; tot[0]+=k            # c(s)-1 sextics and at most one quartic in each of the k classes
    return tot
def one_block_maj(k,n,P):
    co=safe_poly(k); A=sum(max(c,0)*Q(P)**(e-k) for e,c in enumerate(co))
    m=A*Q(P)**k; R=Q(P)**(2*n)*(1-Q(1,P**(2*n))); D=Q(P)**(k*n)
    if k==2: R=min(R,D*(1-Q(1,3**n)))            # d = 9 case covered by the charged bound when p = 3
    from threshold import VAR, MEAN
    from split import root as rt
    s=Q(1,2)+Q(4*D)/(2*D-4*m)**2
    b=[Q(0)]*7; mu=[Q(0)]*7
    for l,v in VAR.items(): b[len(l)-1]+=v
    for l,v in MEAN.items(): mu[len(l)-1]+=v
    for kk in range(1,7):                       # all degree sequences with all counts replaced by m: beta_k <= b_k m^(k+1)
        s+=rt((4*m)**(kk-1)*b[kk]*m**(kk+1)/R**kk)
        if kk>1: s+=rt((4*m)**(kk-1)*mu[kk]/R**(kk-1))
    return s
def multi(p,k,n):
    d=p**k; c={p**i:g(p,k,i)-(g(p,k,i-1) if i else 0) for i in range(k+1)}; L=layout2(d,n,c); b=(99.,)
    for cuts in ([()]+[(1,)]+[(1,2)]+[(1,j) for j in range(3,min(len(L),6))]+[(1,2,j) for j in range(3,min(len(L),9))]):
        if cuts and cuts[-1]>=len(L): continue
        C=coarsen(L,cuts); v,cur=optimize(C,Q(d)**n)
        if v<b[0]: b=(v,cur,C,cuts)
        if b[0]<.95: break
    ex=bound(b[2],Q(d)**n,[Q(x) for x in b[1]]) if b[0]<1 else Q(99)
    return ex,b
def fam(p0,k,n):
    if n<=k: return None
    P=p0
    while one_block_maj(k,n,P)>=1: P=int(P*1.3)+1
    while not (isp(P) and one_block_maj(k,n,P)<1): P+=1
    ps=[q for q in range(p0,P+1) if isp(q)]; a,b=0,len(ps)-1
    while a<b:
        mid=(a+b)//2
        if one_block_maj(k,n,ps[mid])<1: b=mid
        else: a=mid+1
    P=ps[a]; assert one_block_maj(k,n,P)<1; rows=[]
    for p in ps[:a]:
        ex,bb=multi(p,k,n); rows.append((p,round(float(ex)+5e-5,4),bb[3] if len(bb)>3 else None,[str(x) for x in bb[1]] if len(bb)>1 else None))
        if ex>=1: return ('FAIL',p,rows)
    return P,round(float(one_block_maj(k,n,P))+5e-5,4),rows
if __name__=="__main__":
    if not __debug__: raise SystemExit('assertions must be enabled')
    bad=0
    for a in sys.argv[1:]:
        p0,k,n=map(int,a.split(",")); r=fam(p0,k,n); ok=r is not None and r[0]!='FAIL'; bad+=not ok
        print(f"{'PASS' if ok else 'FAIL'} p>={p0} k={k} n>={n}: "+(f"one block for p>={r[0]} (E<={r[1]}); blocks for "+", ".join(f"p={q}: E'<={e}" for q,e,_,_ in r[2]) if ok else str(r)),flush=True)
    sys.exit(bad>0)
