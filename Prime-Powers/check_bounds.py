#!/usr/bin/env python3
"""Re-evaluates, in exact rational arithmetic with every square root rounded up, the bound E' of Theorem 5 for each entry of bounds.json
(composite d <= 100, exact class sizes) and checks E' < 1.   python3 -B check_bounds.py [bounds.json] [d ...]      needs ../Every-n
Also checks that one block reproduces the bound E of Every-n.pdf (Table 1)."""
import sys, json
from fractions import Fraction as Q
from split import bound, coarsen, N, Rch
from table import cs, layout2
from every_d_N import Nold
from threshold import counts, E, R
if not __debug__: raise SystemExit('assertions must be enabled')
for d,n in ((4,10),(8,11),(9,7),(25,5)):                                   # one block, the counts of Every-n: same value as there
    a,b=counts(d); x=bound([(a,b,Q(1)/R(d,n))],Q(d)**n,[Q(2)]); y=E(d,n,a,b); assert abs(x-y)<Q(1,10**7),(d,n,float(x),float(y))
print("one block agrees with Every-n Table 1 (to 1e-7, the rounding there) at d = 4, 8, 9, 25",flush=True)
a=sys.argv[1:]; f=a.pop(0) if a and a[0].endswith('.json') else 'bounds.json'; only={int(x) for x in a}; bad=0
for r in json.load(open(f)):
    d,n=r['d'],r['n']
    if only and d not in only: continue
    L=layout2(d,n,cs(d)); C=coarsen(L,tuple(r['cuts'])); e=bound(C,Q(d)**n,[Q(k) for k in r['kappa']]); ok=e<1; bad+=not ok
    print(f"{'PASS' if ok else 'FAIL'} d={d} n>={n} E'<={float(e)+5e-5:.4f} blocks={[(x[0],x[1]) for x in C]} (Theorem 11 of Every-n: n>={Nold(d)})",flush=True)
print('ALL PASS' if not bad else f'{bad} FAILURES'); sys.exit(bad>0)
