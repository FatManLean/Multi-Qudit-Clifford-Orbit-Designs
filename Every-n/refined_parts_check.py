"""Checks of refined_parts.py against refined_sectors.py for d = 12 = 4 * 3:
(1) the tests of d are exactly the products of the tests of the parts; (2) the same representatives;
(3) the classes for levels [[2, 4]] have the same sizes and, to 1e-6, the same sector shares as the classes of Section 8.
  python3 -B refined_parts_check.py        (about 3 minutes, needs NumPy, SciPy and mpmath)"""
import itertools
from refined_parts import Split, classes_multi, act, G36
import refined_sectors as RS
from verify import family
sp=Split(4,3); ok=True
def crt(ua,ub):
    return frozenset(tuple(next(x for x in range(12) if x%4==a[i] and x%3==b[i]) for i in range(6)) for a in sp.A.F[ua] for b in sp.B.F[ub])
fam={frozenset(RS.full(T,12)) for T in family(12)}
prod={crt(a,b) for a in range(len(sp.A.F)) for b in range(len(sp.B.F))}
print("tests of d = 12 are the products of the tests of 4 and 3:",prod==fam); ok&=prod==fam
canon=lambda T:min(tuple(sorted(act(T,s,u))) for s,u in G36)
C,allr=RS.counts(12); old=sorted(canon(frozenset(T)) for T in allr[:len(allr)//2]); new=sorted(canon(crt(*r)) for r in sp.reps)
print("same representatives:",old==new); ok&=old==new
for n in (2,9):
    a=classes_multi(sp,n,[[2,4]]); b=RS.class_data(12,3,n)
    for i,nm in ((0,'S6'),(1,'O6')):
        same=a[i]['count']==b[nm]['count'] and all(abs(float(a[i]['frac'][s])-float(b[nm]['frac'][s]))<=1e-6*max(1,float(b[nm]['frac'][s])) for s in b[nm]['frac'])
        print(f"n={n} class {nm}: sizes {a[i]['count']} and {b[nm]['count']}, shares agree: {same}"); ok&=same
print("ALL MATCH" if ok else "MISMATCH")
