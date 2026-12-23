#!/usr/bin/env python3
"""Run two_q.py's single-q check for every prime in a range, trying a few radius pairs.
   python3 -B two_q_batch.py n qlo qhi"""
import sys, time
from fractions import Fraction as Q
import two_q as T
import schmidt_sym as SS
n,lo,hi=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
b=SS.blocks(2**n,6)
KS=[(Q(a),Q(c)) for a in ("5/2","11/4","3","13/4","7/2","4","9/2","5") for c in ("5/4","3/2","13/8","7/4","15/8","2")]
bad=0
for q in range(lo,hi+1):
    if not T.is_prime(q): continue
    t=time.time(); m=T.diag_orbits(q)-1; x=q**n
    U={k:[Q(0),Q(0)] for k in range(1,7)}
    for (a,i,j),(V,M,D) in b.items():
        k=i+j; w=Q(T.factorial(i)*T.factorial(j),T.factorial(k)); ev=lambda P:sum(c*x**e for e,c in enumerate(P))
        U[k][0]+=w*Q(ev(V),ev(D))
        if k>=2: U[k][1]+=w*Q(ev(M)**2,ev(D))
    e,kO,kS=min((T.Ebound(n,q,m-2,kO,kS,U),kO,kS) for kO,kS in KS)
    bad+=e>=1
    print(f"n={n}, q={q}: m <= {m}, m_O <= {m-2}, radii kO={kO} kS={kS}: E' <= {float(e):.4f}  {'< 1' if e<1 else 'FAIL'}   ({time.time()-t:.0f}s)",flush=True)
sys.exit(bad>0)
