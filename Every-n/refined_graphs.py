"""Graphs of the moments of A_k: all perfect matchings of the free slots (no pair inside a vertex), grouped by the multiplicity
matrix, 2-connected ones only; best order per graph; transfer sums along a fixed order.  Exact rationals."""
from math import comb, factorial, prod
from fractions import Fraction as Fr
from functools import lru_cache
from math import isqrt
def root(x):
    """rational upper bound for sqrt(x), relative precision 2^-60"""
    x=Fr(x)
    if x<=0: return Fr(0)
    m=max(0,60-(x.numerator.bit_length()-x.denominator.bit_length())//2); S=1<<m
    return Fr(isqrt(x.numerator*S*S//x.denominator)+1,S)
@lru_cache(None)
def pm(u):
    u=tuple(sorted((x for x in u if x),reverse=True))
    if not u: return 1
    if sum(u)%2 or u[0]>sum(u[1:]): return 0
    r=0; rest=list(u[1:])
    for i,x in enumerate(rest):
        v=rest[:]; v[i]-=1; r+=x*pm(tuple([u[0]-1]+v))
    return r
def _matrices(u):
    n=len(u)
    def rec(i,left,cur):
        if i==n-1:
            if left[i]==0: yield dict(cur)
            return
        def fill(j,rem,left,cur):
            if j==n:
                if rem==0: yield from rec(i+1,left,cur)
                return
            for x in range(min(rem,left[j])+1):
                l2=list(left); l2[j]-=x; yield from fill(j+1,rem-x,l2,cur+[((i,j),x)] if x else cur)
        yield from fill(i+1,left[i],left,cur)
    yield from rec(0,list(u),[])
def _conn(V,M,drop=None):
    vs=[v for v in range(V) if v!=drop]; seen={vs[0]}; st=[vs[0]]
    while st:
        x=st.pop()
        for y in vs:
            if y not in seen and M[x][y]: seen.add(y); st.append(y)
    return len(seen)==len(vs)
@lru_cache(None)
def graphs2(l,c):
    """(M, count) for the 2-connected graphs; l = degrees (root first), c = 1 (mean) or 2 (two linked copies)"""
    k=len(l)-1; u=[l[0]-k]+[x-1 for x in l[1:]]; U=u*c; V=(k+1)*c; pf=prod(factorial(x) for x in U); out={}
    tot=0
    for m in _matrices(U):
        cnt=pf//prod(factorial(x) for x in m.values()); tot+=cnt
        M=[[0]*V for _ in range(V)]
        for (i,j),x in m.items(): M[i][j]+=x; M[j][i]+=x
        for cc in range(c):
            for i in range(1,k+1): a=cc*(k+1); M[a][a+i]+=1; M[a+i][a]+=1
        if _conn(V,M) and all(_conn(V,M,v) for v in range(V)):
            key=tuple(map(tuple,M)); out[key]=out.get(key,0)+cnt
    assert tot==pm(tuple(U))
    return tuple(out.items())
def lam(L,t,a,deg,M=None,v=None,side=None,typ=None):
    if a==0 or a==deg: return Fr(1)
    if a%2: return L[t]['od']
    x=L[t]['ev']
    if 'evr' in L[t] and M is not None:     # two edges on one side going to one vertex: only the sectors its class has
        bb=a if a==2 else deg-a
        if bb==2:
            nb=[j for j in side if j!=v and M[v][j]]
            if len(nb)==1: x=L[t]['evr'].get(typ[nb[0]],x)
        return x
    if 'evo' in L[t] and M is not None:
        b=a if a==2 else deg-a
        if b==2:
            nb=[j for j in side if j!=v and M[v][j]]
            if len(nb)==1 and typ[nb[0]][0]=='O': x=L[t]['evo']
    return x
def value_order(M,typ,L):
    """upper bound sqrt(prod lambda) over inner vertices, minimised exactly over st-orders by dynamic programming"""
    V=len(M); deg=[sum(r) for r in M]; full=(1<<V)-1
    def x(v,mask):
        a=sum(M[v][j] for j in range(V) if mask>>j&1); rest=full&~mask&~(1<<v)
        if a==2: side=[j for j in range(V) if mask>>j&1]
        elif deg[v]-a==2: side=[j for j in range(V) if rest>>j&1]
        else: side=[]
        return lam(L,typ[v],a,deg[v],M,v,side,typ)
    @lru_cache(None)
    def f(mask):
        rest=[v for v in range(V) if not mask>>v&1]
        if len(rest)==1: return Fr(1)
        b=None
        for v in rest:
            if any(M[v][j] for j in range(V) if mask>>j&1) and any(M[v][j] for j in rest if j!=v):
                y=f(mask|1<<v)
                if y is None: continue
                z=x(v,mask)*y
                if b is None or z<b: b=z
        return b
    vals=[f(1<<s) for s in range(V)]; P=min(v for v in vals if v is not None)
    return root(P)
def transfer(l,typ,L,copies):
    """sum over all matchings of an upper bound along a fixed order (root, O leaves, S leaves; second copy reached by edges); exact"""
    k=len(l)-1; sq={}
    def s(t,a,dg):
        if a==0 or a==dg: return Fr(1)
        key=(t,a%2)
        if key not in sq: sq[key]=root(L[t]['od'] if a%2 else L[t]['ev'])
        return sq[key]
    def ff(g,b):
        r=1
        for i in range(b): r*=g-i
        return r
    leaves=[(l[i],typ[i]) for i in range(1,k+1)]
    old=all(t[0] in 'SO' for t in typ)
    cev={}
    for t in typ: cev[t[0]]=min(cev.get(t[0],L[t]['ev']),L[t]['ev'])
    first=sorted(leaves,key=lambda x:(x[1][0]=='S',x)) if old else sorted(leaves,key=lambda x:(cev[x[1][0]],x))
    dist={l[0]-k:Fr(1)}
    for idx,(dg,t) in enumerate(first):
        nd={}; last=(copies==1 and idx==k-1)
        for g,w in dist.items():
            for b in range(min(g,dg-1)+1):
                ng=g-b+(dg-1-b)
                if last and ng: continue
                f=Fr(1) if last else s(t,1+b,dg)
                nd[ng]=nd.get(ng,0)+w*comb(dg-1,b)*ff(g,b)*f
        dist=nd
    if copies==1: return dist.get(0,Fr(0))
    cnt={}
    for x in leaves: cnt[x]=cnt.get(x,0)+1
    keys=sorted(cnt)
    @lru_cache(None)
    def go(g,r,rem,placed,rootin,known):
        nleft=sum(rem)
        if nleft==0:
            if rootin: return Fr(1) if g==0 else Fr(0)
            return Fr(factorial(g)) if g==r else Fr(0)
        if rootin:
            tot=Fr(0)
            if old: i=max(range(len(keys)),key=lambda i:(rem[i]>0,keys[i][1][0]=='O'))
            else: i=max(range(len(keys)),key=lambda i:(rem[i]>0,-cev[keys[i][1][0]]))
            dg,t=keys[i]
            nr=tuple(x-(j==i) for j,x in enumerate(rem)); lastv=nleft==1
            for b in range(min(g,dg-1)+1):
                ng=g-b+dg-1-b
                if lastv and ng: continue
                tot+=comb(dg-1,b)*ff(g,b)*(Fr(1) if lastv else s(t,1+b,dg))*go(ng,0,nr,placed+1,True,0)
            return tot
        if g==0:
            a=known+placed
            if a==0: return Fr(0)
            return s(typ[0],a,l[0])*go(r,0,rem,placed,True,0)
        tot=Fr(0)
        if r: tot+=r*go(g-1,r-1,rem,placed,False,known+1)
        for i,(dg,t) in enumerate(keys):
            if not rem[i]: continue
            nr=tuple(x-(j==i) for j,x in enumerate(rem)); lab=rem[i]
            for b in range(min(g-1,dg-2)+1):
                ng=g-1-b+dg-2-b
                tot+=lab*(dg-1)*comb(dg-2,b)*ff(g-1,b)*s(t,1+b,dg)*go(ng,r,nr,placed+1,False,known)
        return tot
    return sum(w*go(g,l[0]-k,tuple(cnt[x] for x in keys),0,False,0) for g,w in dist.items() if w and g)
