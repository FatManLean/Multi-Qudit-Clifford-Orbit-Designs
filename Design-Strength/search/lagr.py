"""Stochastic Lagrangian subspaces of F_p^t x F_p^t and their S_t x S_t orbits (dimension of invariants of bidegree (t,t), n>=t-1)."""
import sys, itertools
def rref(rows,p):
    rows=[list(r) for r in rows]; out=[]; c=0; n=len(rows[0]); piv=[]
    while rows and c<n:
        k=next((i for i,r in enumerate(rows) if r[c]%p),None)
        if k is None: c+=1; continue
        r=rows.pop(k); iv=pow(r[c],-1,p); r=[x*iv%p for x in r]
        rows=[[ (x-q[c]*y)%p for x,y in zip(q,r)] for q in rows]
        out=[[ (x-q[c]*y)%p for x,y in zip(q,r)] for q in out]; out.append(r); c+=1
    return tuple(map(tuple,out))
def lagrangians(t,p):
    """isotropic for x.x-y.y (mod p; for p=2 the quadratic form mod 4), containing the all-ones vector. DFS over transposition-like generators is avoided: build up by extending isotropic subspaces."""
    sg=[1]*t+[p-1]*t if p>2 else [1]*t+[-1]*t
    mod=p if p>2 else 4
    q=lambda v: sum(s*x*x for s,x in zip(sg,v))%mod
    b=lambda v,w: sum(s*x*y for s,x,y in zip(sg,v,w))%p
    one=tuple([1]*(2*t))
    # start: diagonal subspace; neighbours: for Lagrangian T and singular vector v not in T: (T cap v^perp)+v
    start=rref([[1 if j in(i,i+t) else 0 for j in range(2*t)] for i in range(t)],p)
    seen={start}; todo=[start]
    while todo:
        T=todo.pop()
        # all neighbours: hyperplanes H of T containing one; H^perp/H is a hyperbolic plane with 2 singular lines
        # T/one has dimension t-1; hyperplanes <-> functionals f on T vanishing on one
        for f in itertools.product(range(p),repeat=t):
            nz=next((x for x in f if x),0)
            if nz!=1: continue
            # value of functional on the row basis
            co=[one[next(j for j,x in enumerate(r) if x)] for r in T]      # one = sum co_i row_i (rref pivots)
            if sum(a*c for a,c in zip(f,co))%p: continue
            i0=next(i for i,x in enumerate(f) if x); H=[]
            for i in range(t):
                if i!=i0: H.append([(x-f[i]*pow(f[i0],-1,p)*y)%p for x,y in zip(T[i],T[i0])])
            H=rref(H,p)
            # solve for w in H^perp, not in T, singular: H^perp = T + <u>
            u=perp_extra(H,T,sg,p)
            w0=T[i0]; found=None
            for c in range(p):
                w=[(x+c*y)%p for x,y in zip(u,w0)]
                if q(w)==0 and b(w,w0)%p: found=w; break
            if found is None: continue
            N=rref(list(H)+[found],p)
            if N not in seen: seen.add(N); todo.append(N)
    return seen
def perp_extra(H,T,sg,p):
    # basis of H^perp by linear algebra
    n=len(sg); M=rref([[s*x%p for s,x in zip(sg,h)] for h in H],p); piv=[next(j for j,x in enumerate(r) if x) for r in M]; free=[j for j in range(n) if j not in piv]
    for j in free:
        v=[0]*n; v[j]=1
        for r,c in zip(M,piv): v[c]=-r[j]%p
        if len(rref(list(T)+[v],p))>len(T): return v
def orbits(S,t,p):
    S=set(S); idx={T:i for i,T in enumerate(S)}; L=list(idx); par=list(range(len(L)))
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    gens=[]
    for off in (0,t):
        a=list(range(2*t)); a[off],a[off+1]=a[off+1],a[off]; gens.append(a)
        a=list(range(2*t)); a[off:off+t]=a[off+1:off+t]+[a[off]]; gens.append(a)
    for i,T in enumerate(L):
        for g in gens:
            U=rref([[r[g[j]] for j in range(2*t)] for r in T],p); x,y=fd(i),fd(idx[U])
            if x!=y: par[x]=y
    n=len({fd(i) for i in range(len(L))}); reps={}
    for i,T in enumerate(L): reps.setdefault(fd(i),T)
    # self-transpose merging for real states
    sw=list(range(t,2*t))+list(range(t))
    for i,T in enumerate(L):
        U=rref([[r[sw[j]] for j in range(2*t)] for r in T],p); x,y=fd(i),fd(idx[U])
        if x!=y: par[x]=y
    real=len({fd(i) for i in range(len(L))})
    return n,real,list(reps.values())
if __name__=='__main__':
    from math import prod
    for t,ps in ((2,(2,3,5,7)),(3,(2,3,5,7,11,13,17,19)),(4,(2,3,5,7,11,13)),(5,(2,3,5))):
        for p in ps:
            S=lagrangians(t,p); want=prod(p**k+1 for k in range(t-1)); n,r,_=orbits(S,t,p)
            print(f"t={t} p={p} subspaces={len(S)} expected={want} orbits={n} orbits_with_transpose={r}",flush=True)
