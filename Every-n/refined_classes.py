#!/usr/bin/env python3
"""Refined bound E'' with classes defined by exact kernels (Section 9 of Every-n.pdf).  Exact rational arithmetic.
  python3 -B refined_classes.py cA cB levels n k_A k_B ...     evaluate with the given radii, one per class
  python3 -B refined_classes.py cA cB levels n opt             search radii on a grid, then evaluate
d = cA cB with gcd(cA, cB) = 1; levels, e.g. "[[2]]", lists the sectors (by order) that define the classes."""
import sys, time
from fractions import Fraction as Fr
import refined as R
from refined_parts import Split, classes_multi, quartics_multi, order_count, divisors
def charge_bounds(d,n):
    """lower bounds C_2, C_3 for the dimension of a nonzero G-invariant subspace of charge 2 and 3 (Lemma 9: displacements,
    the binary Clifford group for d = 2 mod 4, part (iii) for d = 4 mod 8, parts (i) and (ii) for the 3-part, each times the
    displacements of the complementary factor)"""
    if d%4==2: c2=Fr(2**(n-1)*(2**n-1))*Fr(d//2)**n
    elif d%8==4: c2=Fr(4**n-2**n)*Fr(d//4)**n
    elif d%2==0: c2=Fr(d//2)**n
    else: c2=Fr(d)**n
    if d%3: c3=Fr(d)**n
    elif d%9: c3=Fr(3**n-1,2)*Fr(d//3)**n
    elif d%27: c3=Fr(9**n-3**n,2)*Fr(d//9)**n
    else: c3=Fr(d//3)**n
    return c2,c3
def lambdas(d,n,info,c2,c3):
    """squared relative flattenings by type: 'ev' (even, all sectors), 'od' (odd), 'evr'[u] (even, two edges to one vertex of
    type u: only the sectors where the class of u has weight)"""
    D=Fr(d)**n; L={}; Ns={s:order_count(d,n,s) for s in divisors(d) if s>1}
    od6=max(Fr(1,2)/D,Fr(9,20)/D,Fr(1,20)/c3); od4=Fr(1,2)/D
    supp={t:[s for s in Ns if v['frac'][s]>0] for t,v in info.items()}
    for t,v in info.items():
        w0,w2,od=(Fr(3,5),Fr(1,5),od6) if t[1]=='6' else (Fr(2,3),Fr(1,6),od4)
        val={s:w0*v['frac'][s]/Ns[s] for s in Ns}
        L[t]={'ev':max(list(val.values())+[w2/c2]),'od':od,'evr':{u:max([val[s] for s in supp[u]]+[w2/c2]) for u in info}}
    return L
def setup(cA,cB,levels,n):
    d=cA*cB; sp=Split(cA,cB); cs=classes_multi(sp,n,levels); qs=quartics_multi(d,n,levels); info={}
    for i,(c6,c4) in enumerate(zip(cs,qs)):
        if c6['count']: info["ABCDEFG"[i]+'6']=c6
        if c4['count']: info["ABCDEFG"[i]+'4']=c4
    c2,c3=charge_bounds(d,n); L=lambdas(d,n,info,c2,c3); cl={}
    for t,v in info.items(): cl.setdefault(t[0],[]).append((t,int(t[1]),v['count']))
    return info,L,cl,R.blocks(cl,L)
GRID=[Fr(x) for x in ("1","5/4","3/2","7/4","2","9/4","5/2","3","7/2","4","9/2","5","6","7","8","10","12","14","17","20","24","28","32","40","48","64")]
def search(B,cl,D):
    names=sorted(cl); best=None
    for s0 in ("2","4","8"):
        k={c:Fr(s0) for c in names}
        try: cur=R.Ebound(B,cl,k,D)[0]
        except AssertionError: continue
        for it in range(8):
            imp=False
            for c in names:
                for g in GRID:
                    k2=dict(k); k2[c]=g
                    try: v=R.Ebound(B,cl,k2,D)[0]
                    except AssertionError: continue
                    if v<cur: cur,k,imp=v,k2,True
            if not imp: break
        if best is None or cur<best[0]: best=(cur,k)
    return best[1]
if __name__=="__main__":
    if not __debug__: raise SystemExit('assertions must be enabled')
    cA,cB=map(int,sys.argv[1:3]); levels=eval(sys.argv[3]); n=int(sys.argv[4]); d=cA*cB; t=time.time()
    info,L,cl,B=setup(cA,cB,levels,n)
    k=search(B,cl,Fr(d)**n) if sys.argv[5]=='opt' else dict(zip(sorted(cl),map(Fr,sys.argv[5:])))
    E,parts=R.Ebound(B,cl,k,Fr(d)**n)
    print(f"d={d} n={n} levels={levels} classes "+" ".join(f"{t} {v['count']}" for t,v in info.items())+" radii "+" ".join(f"{c}={k[c]}" for c in sorted(k))+f": E'' <= {float(E):.4f}  {'< 1' if E<1 else 'FAIL'}  ({time.time()-t:.0f}s)")
    sys.exit(0 if E<1 else 1)
