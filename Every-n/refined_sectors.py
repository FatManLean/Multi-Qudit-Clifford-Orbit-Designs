"""Exact charge-0 sector shares of the classes S and O for d = m q, any n.
For two tests the (ket 1, bra 1) flattenings of r_T and r_T' have, in the span of the W_v with v of order dividing s,
inner product x_s = (s/d) #{entry pairs with equal copies 2 and 3, equal shift B1 - A1 in (d/s)Z, A1 = A1' mod s};
for n particles it is a product over particles, so the compressions Pi r_T^n Pi have exact sector Gram matrices."""
import itertools, numpy as np, scipy.sparse as sp
from fractions import Fraction as Fr
from verify import family
PERM=list(itertools.permutations(range(3)))
def divisors(d): return [k for k in range(1,d+1) if d%k==0]
def mobius(n):
    r=1;k=2
    while k*k<=n:
        if n%k==0:
            n//=k
            if n%k==0: return 0
            r=-r
        k+=1
    return -r if n>1 else r
def order_count(d,n,s): return sum(mobius(s//t)*t**(2*n) for t in divisors(s))
def full(T,d): return sorted(set(tuple((v+x)%d for v in w) for w in T for x in range(d)))
def act(T,s,t): return [tuple(w[i] for i in s)+tuple(w[3+i] for i in t) for w in T]
def is_lower(T): return any(all(w[i]==w[3+j] for w in T) for i in range(3) for j in range(3))
def is_H(T,q): return any(all((w[3+pi[i]]-w[i])%q==0 for w in T for i in range(3)) for pi in PERM)
def _Q(T,d):
    T=np.array(T); key=((T[:,1]*d+T[:,2])*d+T[:,4])*d+T[:,5]; col=T[:,0]*d+(T[:,3]-T[:,0])%d
    return sp.csr_matrix((np.ones(len(T),dtype=np.int64),(key,col)),shape=(d**4,d*d))
def counts(d):
    """integer counts C[a,b,i,j,s] for representatives a,b (and their transposes) and permutation pairs i,j"""
    F=[full(T,d) for T in family(d)]; seen=set(); reps=[]
    for T in F:
        c=min(tuple(sorted(act(T,s,u))) for s in PERM for u in PERM)
        if c not in seen: seen.add(c); reps.append(T)
    allr=reps+[[w[3:]+w[:3] for w in T] for T in reps]; K=len(allr); divs=divisors(d)
    a1=np.arange(d*d)//d; de=np.arange(d*d)%d
    Ks=np.array([(de[:,None]==de[None,:])&(de[:,None]%(d//s)==0)&((a1[:,None]-a1[None,:])%s==0) for s in divs],dtype=np.int64)
    Q=[[_Q(act(T,s,t),d) for s in PERM for t in PERM] for T in allr]; QT=[[x.T.tocsr() for x in r] for r in Q]
    C=np.zeros((K,K,36,36,len(divs)),dtype=np.int64)
    for a in range(K):
        for b in range(a,K):
            for i in range(36):
                for j in range(36):
                    M=(QT[a][i]@Q[b][j]).toarray(); C[a,b,i,j]=(Ks*M[None]).sum((1,2))
            C[b,a]=C[a,b].transpose(1,0,2)
    return C,allr
_cache={}
def _sec(d,n):
    if d not in _cache: _cache[d]=counts(d)
    C,allr=_cache[d]; divs=divisors(d); K=len(allr); P={}
    for i,t in enumerate(divs):
        P[t]=[[None]*K for _ in range(K)]
        for a in range(K):
            for b in range(K):
                u,c=np.unique(C[a,b,:,:,i],return_counts=True)
                P[t][a][b]=Fr(sum(int(x)**n*int(m) for x,m in zip(u,c)))*Fr(t,d)**n/1296
    return {s:[[sum(mobius(s//t)*P[t][a][b] for t in divs if s%t==0) for b in range(K)] for a in range(K)] for s in divs},allr
def _psd(M):
    A=[r[:] for r in M]; n=len(A)
    for k in range(n):
        if A[k][k]<0: return False
        if A[k][k]==0:
            if any(A[k][j]!=0 for j in range(k+1,n)): return False
            continue
        for i in range(k+1,n):
            f=A[i][k]/A[k][k]
            for j in range(k+1,n): A[i][j]-=f*A[k][j]
    return True
def lam_up(W,N,digits=8):
    """certified mu >= largest eigenvalue of N^{-1/2} W N^{-1/2}: mu*N - W is checked positive semidefinite exactly"""
    if all(x==0 for r in W for x in r): return Fr(0)
    Wf=np.array([[float(x) for x in r] for r in W]); Nf=np.array([float(x) for x in N])
    est=np.linalg.eigvalsh(Wf/np.sqrt(np.outer(Nf,Nf)))[-1]
    mu=Fr(max(est,1e-30)*(1+1e-7)).limit_denominator(10**digits) or Fr(1,10**digits)
    while not _psd([[(mu*N[i] if i==j else 0)-W[i][j] for j in range(len(N))] for i in range(len(N))]): mu=mu*Fr(1001,1000)+Fr(1,10**(digits+30))
    return mu
def class_data(d,q,n):
    sec,allr=_sec(d,n); K=len(allr); h=K//2
    tot=[[sum(M[a][b] for M in sec.values()) for b in range(K)] for a in range(K)]
    def par(M,sg): return [[M[a][b]+sg*M[a][b+h]+sg*M[a+h][b]+M[a+h][b+h] for b in range(h)] for a in range(h)]
    G={sg:par(tot,sg) for sg in (1,-1)}; Ms={s:{sg:par(M,sg) for sg in (1,-1)} for s,M in sec.items()}
    def ip(u,v,M):
        if u[0]!=v[0]: return Fr(0)
        A=M[u[0]]; return sum(u[1][a]*A[a][b]*v[1][b] for a in range(h) if u[1][a] for b in range(h) if v[1][b])
    def gs(base,cands):
        out=[]
        for sg,a in cands:
            c=(sg,[Fr(int(i==a)) for i in range(h)])
            for b,nb in base+out:
                if b[0]==sg:
                    f=ip(b,c,G)/nb
                    if f: c=(sg,[x-f*y for x,y in zip(c[1],b[1])])
            nc=ip(c,c,G)
            if nc>0: out.append((c,nc))
        return out
    fam=[(1,a) for a in range(h)]+[(-1,a) for a in range(h)]
    low=gs([],[t for t in fam if is_lower(allr[t[1]])]); S=gs(low,[t for t in fam if is_H(allr[t[1]],q)]); O=gs(low+S,fam)
    out={}
    for nm,B in (("S6",S),("O6",O)):
        N=[nb for _,nb in B]; fr={}
        for s,M in Ms.items():
            W=[[ip(b1,b2,M) for b2,_ in B] for b1,_ in B]
            if s==1: assert all(x==0 for r in W for x in r)
            else: fr[s]=lam_up(W,N)
            if s%q: 
                if nm=="O6": assert all(x==0 for r in W for x in r), "class O has weight in a sector without a Z_q component"
        out[nm]=dict(count=len(B),frac=fr)
    out["S4"]=quartics(d,n)
    return out
def quartics(d,n):
    """harmonic invariant quartics: compressions of A_e = sum_{v in eZ^2n} W_v (x) W_v^dagger; all lie in class S"""
    divs=divisors(d); D=d**n; keys=sorted(set(min(e,d//e) for e in divs))
    def bvec(e):
        b={f:Fr(0) for f in divs}; b[e]+=Fr(1,2); b[d//e]+=Fr(1,2)*Fr((d//e)**(2*n),D); return b
    S=lambda b,s:sum(b[f] for f in divs if (d//s)%f==0)
    ip=lambda b,c:sum(order_count(d,n,s)*S(b,s)*S(c,s) for s in divs)
    one=bvec(1); H=[]
    for e in keys:
        if e==1: continue
        b=bvec(e); f=ip(one,b)/ip(one,one); b={k:b[k]-f*one[k] for k in divs}
        for hh,nh in H:
            f=ip(hh,b)/nh; b={k:b[k]-f*hh[k] for k in divs}
        if ip(b,b)>0: H.append((b,ip(b,b)))
    fr={}
    for s in divs:
        W=[[order_count(d,n,s)*S(u,s)*S(v,s) for v,_ in H] for u,_ in H]
        if s==1: assert all(x==0 for r in W for x in r)
        else: fr[s]=lam_up(W,[nh for _,nh in H])
    return dict(count=len(H),frac=fr)
def charge_bounds(d,n):
    """lower bounds for the dimension of a nonzero G-invariant subspace of charge 2 and of charge 3 (Lemma 9 and its proof)"""
    from math import gcd
    assert d not in (4,6,9)
    if d%4==0 and d%8:                      # part (iii) for the Z_4 part, displacements for the odd part
        c2=Fr(4**n-2**n)*Fr(d//4)**n
    elif d%2==0 and d%4:                    # binary Clifford group on the Z_2 part (the case d = 6 of Lemma 9)
        c2=Fr(2**(n-1)*(2**n-1))*Fr(d//2)**n
    else: c2=Fr(d//gcd(d,2))**n
    if d%3==0 and d%9: c3=Fr(3**n-1,2)*Fr(d//3)**n
    else: c3=Fr(d//gcd(d,3))**n
    return c2,c3
