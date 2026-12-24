#!/usr/bin/env python3
"""The bound of Section 10 of Every-n.pdf: class sums carried through the graphs, pairs of edges resolved by sector.
  python3 -B pair_bound.py cA cB n opt [full3]              search the radii, then evaluate
  python3 -B pair_bound.py cA cB n A6=.. B6=.. A4=.. B4=.. [full3]   evaluate with these radii
d = cA cB, gcd(cA, cB) = 1, d even.  Class A sees the order-2 sector, class B does not; 6 and 4 are the degrees; one radius each.
full3 enumerates all third-order graphs instead of splitting them into two copies (slower, slightly sharper).
Shares are exact and certified (pair_shares.py).  The graph sums (pair_graphs.cpp) use nonnegative doubles only: inputs are rounded
up and the result is multiplied by 1 + 1e-6, far more than the accumulated rounding error."""
import sys, os, time, itertools, ctypes, subprocess, math
import numpy as np
from fractions import Fraction as Fr
from math import comb, factorial, prod, sqrt
from functools import lru_cache
from pair_shares import Split, shares, quartics_multi, divisors, order_count
from refined_graphs import pm, _conn
HERE=os.path.dirname(os.path.abspath(__file__)); SO=os.path.join(HERE,'pair_graphs.so'); SRC=os.path.join(HERE,'pair_graphs.cpp')
if not os.path.exists(SO) or os.path.getmtime(SO)<os.path.getmtime(SRC): subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','-o',SO,SRC],check=True)
lib=ctypes.CDLL(SO); ptr=lambda x:x.ctypes.data_as(ctypes.c_void_p); ints=lambda x:ptr(np.array(x,np.int32))
for f in ('plain_one','pairs_one','split_all','split_noteven','mean_split'): getattr(lib,f).restype=ctypes.c_double
def up(x):
    """double >= x"""
    x=Fr(x); y=float(x)
    while Fr(y)<x: y=math.nextafter(y,math.inf)
    return y
def rup(x): return math.nextafter(sqrt(up(x)),math.inf)
def charge_bounds(d,n):
    """least dimension of a nonzero G-invariant subspace of charge 2 and 3 (Lemma 9 here and the charge lemma of Prime-Powers.pdf)"""
    D=Fr(d)**n; assert n>=2 and d>2
    c2=D if d%2 else max(D*(1-Fr(1,2**n)), Fr(2**(n-1)*(2**n-1))*Fr(d//2)**n if d%4==2 else 0)
    c3=D if d%3 else D*(1-Fr(1,3**n))/2
    return c2,c3
def tables(cA,cB,n,s2=2,bounds=None):
    d=cA*cB; S=Split(cA,cB); D=Fr(d)**n; N={s:Fr(order_count(d,n,s)) for s in divisors(d) if s>1}; R=[s for s in N if s!=s2]; c2,c3=bounds or charge_bounds(d,n)
    T={}
    for c,o in shares(S,n,s2).items(): T[c+'6']=dict(l=6,M=o['count'],tr=o['tr'],mx=o['mx'])
    for c,q in zip('AB',quartics_multi(d,n,[[s2]])):
        if q['count']: T[c+'4']=dict(l=4,M=q['count'],f=q['frac'])
    names=list(T); nt=len(names); F=np.zeros((2,nt,27)); O=np.zeros((nt,27,8,3)); L=np.zeros((nt,7,3)); Fro=np.zeros((nt,2))
    for t,nm in enumerate(names):
        v=T[nm]; M=v['M']; l=v['l']; Fro[t]=rup(M),1.
        if l==6:
            tr=lambda k,s:v['tr'].get((k,s),Fr(0)); mx=lambda k,s:v['mx'].get((k,s),Fr(0)); w0,w2,wo=Fr(3,5),Fr(1,5),max(Fr(9,20)/D,Fr(1,20)/c3)
            f1=max(w0*tr('f',s)/N[s] for s in N); f2=max(w0*mx('f',s)/N[s] for s in N)
        else:
            f=v['f']; w0,w2,wo=Fr(2,3),Fr(1,6),Fr(1,2)/D; f1=f2=max(w0*f[s]/N[s] for s in N)      # quartic shares have rank one in each sector
        ptr_,pin,pno=max(f1,M*w2/c2),max(f2,M*w2/c2),max(f2,w2/c2); o1=Fr(1,2)/D
        for a in range(1,l):
            if a%2==0: x=(ptr_,ptr_,pno) if l==4 else ((pin,ptr_,pno) if a==2 else (ptr_,pin,pno))
            elif l==6 and a==3: x=(M*wo,M*wo,wo)
            else: x=(o1,M*o1,o1) if a==1 else (M*o1,o1,o1)
            for j in range(3): L[t,a,j]=rup(x[j])
        if l==6:
            a,b,c=Fr(2,5),Fr(1,5),Fr(1,10); RT=lambda g,k,w:max((w*g(k,s)/N[s] for s in R),default=Fr(0)); sm=lambda g,k:sum(g(k,s) for s in R)
            fro={(0,0,0):(a*tr('p',s2),a*mx('p',s2)),(0,1,1):(a*tr('r',s2),a*mx('r',s2)),(1,1,1):(a*sm(tr,'r'),a*min(Fr(1),sm(mx,'r'))),(0,2,2):(b*tr('f',s2),b*mx('f',s2)),(1,2,2):(b*sm(tr,'f'),b*min(Fr(1),sm(mx,'f')))}
            one={(0,(0,0)):(a*tr('p',s2)/N[s2],a*mx('p',s2)/N[s2]),(0,(1,1)):(a*tr('r',s2)/N[s2],a*mx('r',s2)/N[s2]),(1,(0,1)):(RT(tr,'p',a),RT(mx,'p',a)),(1,(1,1)):(RT(tr,'r',a),RT(mx,'r',a)),
                 (0,(2,2)):(b*tr('f',s2)/N[s2],b*mx('f',s2)/N[s2]),(1,(2,2)):(RT(tr,'f',b),RT(mx,'f',b)),(2,(0,2)):(c*tr('f',s2)/c2,)*2,(2,(1,2)):(c*sm(tr,'f')/c2,)*2}
            for g in itertools.product(range(3),repeat=3):
                x=fro.get(tuple(sorted(g)))
                if not x or x[0]==0: continue
                q=g[0]+3*g[1]+9*g[2]; F[0,t,q],F[1,t,q]=up(x[0]),up(x[1])
                for k in range(3):
                    tt,mm=map(up,one[g[k],tuple(sorted(g[:k]+g[k+1:]))]); O[t,q,1<<k]=(mm,tt,mm); O[t,q,7^(1<<k)]=(tt,mm,mm)
        else:
            for g,x,y,z in ((0,w0*f[s2],w0*f[s2],w0*f[s2]/N[s2]),(1,w0*sum(f[s] for s in R),w0,max(w0*f[s]/N[s] for s in R)),(2,Fr(M,3),Fr(1,3),M*w2/c2)):
                if x==0: continue
                F[0,t,4*g],F[1,t,4*g]=up(x),up(min(x,y)); O[t,4*g,1]=O[t,4*g,2]=up(z)
    return T,D,(names,nt,F,O,L,Fro)
@lru_cache(None)
def even_graphs(ls,copies):
    """2-connected graphs with even multiplicities only (star edges included), with numbers of matchings"""
    k=len(ls)-1; u=([ls[0]-k]+[x-1 for x in ls[1:]])*copies; V=len(u); star={(c*(k+1),c*(k+1)+i) for c in range(copies) for i in range(1,k+1)}; pf=prod(factorial(x) for x in u); out=[]
    def rec(i,j,left,den,ms):
        if i==V-1:
            if left[i]==0:
                M=[[0]*V for _ in range(V)]
                for a,b,x in ms: M[a][b]=M[b][a]=x+((a,b) in star)
                if _conn(V,M) and all(_conn(V,M,v) for v in range(V)): out.append((np.array(M,np.int8),pf//den))
            return
        if j==V:
            if left[i]==0: rec(i+1,i+2,left,den,ms)
            return
        s=(i,j) in star
        for x in range(1 if s else 0,min(left[i],left[j])+1,2):
            l2=list(left); l2[i]-=x; l2[j]-=x; rec(i,j+1,l2,den*factorial(x),ms+[(i,j,x)] if x else ms)
    rec(0,1,u,1,[]); return out
def coefficients(T,tab,full3=False):
    """for every k and every tuple of types: (k, types, variance bound, squared mean bound), without the radii"""
    names,nt,F,O,L,Fro=tab; rows=[]
    for k in range(1,7):
        for x in names:
            if T[x]['l']<k: continue
            for ys in itertools.combinations_with_replacement(sorted(names,key=lambda t:(T[t]['l'],t)),k):
                ty=(x,)+ys; ls=tuple(T[t]['l'] for t in ty); ti=[names.index(t) for t in ty]; g=comb(ls[0],k)**2/prod(factorial(q) for q in ls)*factorial(k)/prod(factorial(ys.count(q)) for q in set(ys)); out=np.zeros(3)
                full=lambda c:(lib.enumerate_all(k,c,ints(ti),ints(ls),nt,ptr(F),ptr(O),ptr(L),ptr(Fro),ptr(out)),out[0]+out[1])[1]
                if k<=2 or (k==3 and full3): v=full(2)
                elif k==3: v=sum(c*lib.pairs_one(k,2,ints(ti),ints(ls),nt,ptr(F),ptr(O),ptr(M)) for M,c in even_graphs(ls,2))+lib.split_noteven(k,ints(ti),ints(ls),nt,ptr(L),ptr(Fro))
                else: v=lib.split_all(k,ints(ti),ints(ls),nt,ptr(L),ptr(Fro))
                m=0. if k==1 else full(1) if k<=4 else lib.mean_split(k,ints(ti),ints(ls),nt,ptr(L),ptr(Fro))
                rows.append((k,ty,g*v,g*m*m))
    return rows
def total(rows,T,D,kap,parts=False):
    r2={t:kap[t]**2*T[t]['M'] for t in T}; V=[0.]*7; Mn=[0.]*7
    for k,ty,v,m in rows:
        f=prod(r2[y] for y in ty[1:])/r2[ty[0]]; V[k]+=f*v; Mn[k]+=f*m
    b=sqrt(sum(1/x**2 for x in kap.values())); rm=max(r2.values()); D=float(D)
    if 2*D<=rm: return math.inf
    last=4*D/(2*D-rm)**2; E=(b+sum(map(sqrt,V))+sum(map(sqrt,Mn))+last)*(1+1e-6)
    return (E,b,[sqrt(x) for x in V[1:]],[sqrt(x) for x in Mn[2:]]) if parts else E
def search(rows,T,D):
    best=None
    for s0 in (1.5,3.,8.):
        k={t:s0 for t in T}; cur=total(rows,T,D,k); st=1.6
        while st>1.004:
            imp=False
            for t in T:
                for f in (st,1/st):
                    k2=dict(k); k2[t]*=f; v=total(rows,T,D,k2)
                    if v<cur*(1-1e-9): cur,k,imp=v,k2,True
            if not imp: st**=.6
        if best is None or cur<best[0]: best=(cur,k)
    return {t:float('%.3g'%x) for t,x in best[1].items()}
if __name__=="__main__":
    if not __debug__: raise SystemExit('assertions must be enabled')
    cA,cB,n=map(int,sys.argv[1:4]); full3='full3' in sys.argv; t0=time.time(); T,D,tab=tables(cA,cB,n); rows=coefficients(T,tab,full3)
    kap=search(rows,T,D) if 'opt' in sys.argv else {a.split('=')[0]:float(a.split('=')[1]) for a in sys.argv[4:] if '=' in a}
    E,b,V,M=total(rows,T,D,kap,True)
    print(f"d={cA*cB} n={n}: equations "+" ".join(f"{t}:{v['M']}" for t,v in T.items())+", radii "+" ".join(f"{t}={x:g}" for t,x in kap.items())+(" full3" if full3 else "")+f": E <= {E:.4f}  {'< 1' if E<1 else 'FAIL'}  ({time.time()-t0:.0f}s)")
    print("   base %.4f, variance by order: %s, mean by order: %s"%(b," ".join("%.4f"%x for x in V)," ".join("%.4f"%x for x in M)))
    sys.exit(0 if E<1 else 1)
