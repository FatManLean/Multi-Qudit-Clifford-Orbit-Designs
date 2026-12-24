#!/usr/bin/env python3
"""Refined bound E'' for d = m q with q prime, q || d (Section 8 of Every-n.pdf).  Exact rational arithmetic, square roots rounded up.
  python3 -B refined.py d q n kS kO
Classes: S = invariant harmonic forms also invariant under (Clifford group of Z_m^n) x U((C^q)^n), O = the rest.
Inner vertices: squared relative flattenings from the exact sector shares of each class (refined_sectors.py), by parity of the
number a of incoming edges.  Variances k <= 2 and means k <= 4: every 2-connected graph with its best order; larger k: a transfer
sum over all matchings along one fixed order.  Blocks are combined in quadrature (Frobenius norm on the unit ball of the radii)."""
import sys, itertools, time
from fractions import Fraction as Fr
from math import comb, factorial, prod
from functools import lru_cache
from refined_graphs import graphs2, value_order, transfer, pm, root
import refined_sectors as RS
def lambdas(d,q,n,fr,c2,c3):
    """fr[type][s]: certified upper bounds of sector shares; c2,c3: lower bounds for G-invariant subspaces of charge 2 and 3"""
    D=Fr(d)**n; L={}; Ns={s:RS.order_count(d,n,s) for s in RS.divisors(d) if s>1}
    od6=max(Fr(1,2)/D,Fr(9,20)/D,Fr(1,20)/c3); od4=Fr(1,2)/D
    for t,(w0,w2,od) in {'S6':(Fr(3,5),Fr(1,5),od6),'O6':(Fr(3,5),Fr(1,5),od6),'S4':(Fr(2,3),Fr(1,6),od4),'O4':(Fr(2,3),Fr(1,6),od4)}.items():
        if t not in fr: continue
        ev=max([w0*fr[t][s]/Ns[s] for s in Ns]+[w2/c2]); L[t]={'ev':ev,'od':od}
        if t[0]=='S': L[t]['evo']=max([w0*fr[t][s]/Ns[s] for s in Ns if s%q==0]+[w2/c2])
    return L
def blocks(cl,L,kv=2,km=4):
    """returns list of (var, mean, X, Y, mult) with var/mean exact rational upper bounds (mean is the squared sum)"""
    out=[]; memo={}
    for k in range(1,7):
        for X in cl:
            for Y in itertools.combinations_with_replacement(sorted(cl),k):
                mult=factorial(k)//prod(factorial(Y.count(y)) for y in set(Y)); var=Fr(0); mean=Fr(0)
                for ts in itertools.product(cl[X],*[cl[y] for y in Y]):
                    l=tuple(t[1] for t in ts); typ=tuple(t[0] for t in ts)
                    if l[0]<k or any(t[2]==0 for t in ts): continue
                    o=sorted(range(1,k+1),key=lambda i:(l[i],typ[i])); ls=(l[0],)+tuple(l[i] for i in o); ty=(typ[0],)+tuple(typ[i] for i in o)
                    g=Fr(comb(l[0],k)**2,prod(factorial(x) for x in l)); N=prod(Fr(t[2]) for t in ts)
                    if (ls,ty) not in memo:
                        if k<=kv: v=sum(c*value_order(M,ty*2,L) for M,c in graphs2(ls,2))
                        else: v=transfer(ls,ty,L,2)
                        m=Fr(0)
                        if k>1: m=sum(c*value_order(M,ty,L) for M,c in graphs2(ls,1)) if k<=km else transfer(ls,ty,L,1)
                        memo[ls,ty]=(v,m)
                    v,m=memo[ls,ty]; var+=N*g*v; mean+=g*m*m
                out.append((var,mean,X,Y,mult))
    return out
def Ebound(B,cl,kap,D):
    m={X:sum(Fr(c) for _,_,c in cl[X]) for X in cl}; r2={X:kap[X]**2*m[X] for X in cl}
    V=[Fr(0)]*7; M=[Fr(0)]*7
    for var,mean,X,Y,mult in B:
        f=mult*prod(r2[y] for y in Y)/r2[X]; V[len(Y)]+=f*var; M[len(Y)]+=f*mean
    base=root(sum(1/kap[X]**2 for X in cl)); rmax=max(r2.values()); assert 2*D>rmax
    parts=(base,[root(x) for x in V[1:]],[root(x) for x in M[2:]],Fr(4)*D/(2*D-rmax)**2)
    return base+sum(parts[1])+sum(parts[2])+parts[3],parts
if __name__=="__main__":
    if not __debug__: raise SystemExit('assertions must be enabled')
    d,q,n=map(int,sys.argv[1:4]); kap={'S':Fr(sys.argv[4]),'O':Fr(sys.argv[5])}; t=time.time()
    info=RS.class_data(d,q,n)
    c2,c3=RS.charge_bounds(d,n)
    L=lambdas(d,q,n,{t:v['frac'] for t,v in info.items()},c2,c3)
    cl={'S':[(t,int(t[1]),info[t]['count']) for t in ('S4','S6') if t in info],'O':[(t,int(t[1]),info[t]['count']) for t in ('O4','O6') if t in info]}
    B=blocks(cl,L); E,parts=Ebound(B,cl,kap,Fr(d)**n)
    print(f"d={d} q={q} n={n}: classes {dict((t,v['count']) for t,v in info.items())}, radii kS={kap['S']} kO={kap['O']}: E'' <= {float(E):.4f}  {'< 1' if E<1 else 'FAIL'}  ({time.time()-t:.0f}s)")
    print("   base %.4f, variance by k: %s, mean by k: %s, last %.2e"%(float(parts[0])," ".join("%.4f"%float(x) for x in parts[1])," ".join("%.4f"%float(x) for x in parts[2]),float(parts[3])))
    sys.exit(0 if E<1 else 1)
