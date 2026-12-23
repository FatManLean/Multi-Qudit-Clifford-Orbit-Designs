#!/usr/bin/env python3
"""Exact verifier for the one-particle certificates (d <= 56 divisible by a square).
  python3 -B verify_single.py single.json [d ...]        same requirements and options as verify.py
State: one real vector P / 2^bits.  Equations K_T = t_T/tau_T - |P|^6 for the kept tests.  The other tests are rational
combinations of the kept ones and |P|^6 on real vectors, which is checked coefficient by coefficient."""
import sys, json, itertools
from fractions import Fraction as Q
import verify as V
from verify import representatives, tau
def monomials(T,d):
    m={}
    for w in T:
        for x in range(d):
            k=tuple(sorted((v+x)%d for v in w)); m[k]=m.get(k,0)+1
    return m
def norm_monomials(d):
    m={}
    for i,j,k in itertools.product(range(d),repeat=3):
        w=tuple(sorted((i,i,j,j,k,k))); m[w]=m.get(w,0)+1
    return m
def check_relations(d,rel,keep,reps):
    assert sorted(keep+[int(k) for k in rel])==list(range(len(reps)))
    mon=[monomials(T,d) for T,_ in reps]; nm=norm_monomials(d)
    for k,row in rel.items():
        q=[Q(x) for x in row]; tot={}; assert len(q)==1+len(keep)      # coefficient of |P|^6, then of the kept tests
        for co,m in zip(q,[nm]+[mon[i] for i in keep]):
            if co:
                for w,v in m.items(): tot[w]=tot.get(w,0)+co*v
        assert {w:v for w,v in tot.items() if v}==mon[int(k)]
        assert q[0]+sum(a*tau(d,1,reps[i][1]) for a,i in zip(q[1:],keep))==tau(d,1,reps[int(k)][1])
def check(rec,reps):
    d=rec['d']; check_relations(d,rec['relations'],rec['keep'],reps); reps=[reps[i] for i in rec['keep']]
    P=[int(x) for x in rec['P'][0]]; act=rec['active']; m=len(reps); S=1<<rec['bits']; rho=Q(1,1<<rec['rho_bits'])
    assert rec['n']==1 and len(rec['P'])==1 and len(P)==d and len(act)==m==len(set(act)) and all(0<=a<d for a in act)
    N=sum(x*x for x in P); assert N>0; val=V.SUMS(d,reps,[1],[[P]],True); F=[];J=[]
    for (T,f),(t,g) in zip(reps,val):
        w=1/tau(d,1,f); F.append((w*t-N**3)/S**6); J.append([(w*g[a]-6*N*N*P[a])/S**5 for a in act])
    C=[[Q(int(x),1<<rec['C_bits']) for x in r] for r in rec['C']]; assert len(C)==m and all(len(r)==m for r in C)
    move=max(abs(sum(C[i][k]*F[k] for k in range(m))) for i in range(m))
    defect=max(sum(abs((i==j)-sum(C[i][k]*J[k][j] for k in range(m))) for j in range(m)) for i in range(m))
    u=Q(max(map(abs,P)),S)+rho                       # t_T and |P|^6 are at most (d u^2)^3 with all coordinates equal to u
    H=30*(d*u*u)**3/(u*u)*(max(1/tau(d,1,f) for _,f in reps)+1); var=max(sum(map(abs,r)) for r in C)*H*rho
    ok=move<=rho/4 and defect+var<Q(1,2)
    print(f"{'PASS' if ok else 'FAIL'} d={d} n=1 equations={m} relations={len(rec['relations'])} move/rho={float(move/rho):.1e} defect={float(defect):.1e} variation={float(var):.1e}",flush=True)
    return ok
if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions must be enabled')
    a=sys.argv[1:]
    if '--pure' in a: V.SUMS=V.sums_pure; a.remove('--pure')
    only=[int(x) for x in a[1:]]; todo=[r for r in json.load(open(a[0])) if not only or r['d'] in only]
    good=sum(check(r,representatives(r['d'])) for r in todo)
    print(('ALL PASS ' if good==len(todo) else 'FAILURES ')+f'{good}/{len(todo)}'); sys.exit(good!=len(todo))
