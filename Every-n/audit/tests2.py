"""Rebuild the tests for a prime q from orthogonal matrices and isotropic lines, and compare as sets with T_{M,z}.

  python3 -B tests2.py        (about a minute)"""
import os, sys, itertools; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from verify import family
def desc(q):
    V=list(itertools.product(range(q),repeat=3)); out=set(); dot=lambda x,y:sum(a*b for a,b in zip(x,y))%q
    units=[v for v in V if dot(v,v)==1]; byc=[]
    for a in units:                                  # columns a,b,c orthonormal, rows summing to 1
        for b in units:
            if dot(a,b): continue
            c=tuple((1-x-y)%q for x,y in zip(a,b))
            if dot(c,c)==1 and dot(a,c)==0 and dot(b,c)==0: byc.append((a,b,c))
    for a,b,c in byc:
        T=set()
        for x in range(q):
            for y in range(q):                       # third input 0
                T.add((x,y,0)+tuple((x*a[i]+y*b[i])%q for i in range(3)))
        out.add(frozenset(T))
    ng=len(out)
    iso=set()
    for v in V:
        if any(v) and dot(v,v)==0 and sum(v)%q==0: iso.add(frozenset(tuple(k*x%q for x in v) for k in range(q)))
    for N1 in iso:
        for N2 in iso:
            T=set()
            for u in N1:
                for w in N2:
                    for c in range(q):
                        r=tuple((x+c)%q for x in u)+tuple((x+c)%q for x in w)
                        if r[2]==0: T.add(r)
            out.add(frozenset(T))
    return out,ng,len(iso)
for q in (5,7,11,13,17,19):
    D,ng,ni=desc(q); F=family(q); chi=1 if q%3==1 else -1
    print(q,"graphs",ng,"expected",2*(q-chi),"isotropic lines",ni,"same set as T_{M,z}:",D==F,flush=True)
