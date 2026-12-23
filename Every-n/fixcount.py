"""Check of the lemma on fixed tests (Section 6): for each prime q the number of tests fixed by permuting inputs by s and outputs by t, by cycle types,
against the formula; and Burnside's count of S3 x S3 orbits on pairs against the orbit count on the tests of d = p q.
  python3 -B fixcount.py"""
import itertools
from fractions import Fraction as Q
from verify import family, shifted, PERM
import pq as P
def ctype(s): return {3:0,1:1,0:2}[sum(s[i]==i for i in range(3))]
def fix(q):
    F=family(q); res={}
    for s in PERM:
        for t in PERM:
            k=(ctype(s),ctype(t))
            if k not in res:
                res[k]=sum(shifted(q,[(w[s[0]],w[s[1]],w[s[2]],w[3+t[0]],w[3+t[1]],w[3+t[2]]) for w in T])==T for T in F)
    return {k:v for k,v in res.items() if v}
def orbits(d):
    F=sorted(family(d),key=sorted); left=set(F); c=0
    for T in F:
        if T in left:
            c+=1
            for s in PERM:
                for t in PERM: left.discard(shifted(d,[(w[s[0]],w[s[1]],w[s[2]],w[3+t[0]],w[3+t[1]],w[3+t[2]]) for w in T]))
    return c
ok=True
for q in (2,3,5,7,11,13,17,19,23,29,31,37,41,43):
    f=fix(q); g=P.fixed(q); good=f==g; ok&=good
    print(f"q={q}: fixed tests {dict(sorted(f.items()))} {'= lemma' if good else '!= '+str(g)}",flush=True)
for p,q in ((2,3),(2,5),(2,7),(2,11),(3,5),(3,7),(3,11),(3,13),(5,7),(5,11),(7,11)):
    b=P.Omega(P.fixed(p),P.fixed(q)); c=orbits(p*q); ok&=b==c
    print(f"d={p*q}: Burnside {b}, orbits of S3 x S3 on the tests {c}",flush=True)
print("ALL MATCH" if ok else "MISMATCH")
