"""Dimensions of the irreducible constituents of Sym^3 (C^d)^{(x)n} under the Clifford group, from the algebra spanned by
E_T = Pi r_T^{(x)n} Pi.  r_T r_T' = mu r_{T o T'} for one particle, with an integer mu."""
import numpy as np, sys, mpmath as mp
from tests import *
def setup(d):
    T={}
    for M,(e1,e2,g) in submodules(d).items():
        for z in range(d//e2):
            A,B=base_set(d,e1,e2,g,z); T[key(d,A,B)]=(A,B)
    lab={}; reps=[]
    for k,(A,B) in T.items():
        if k in lab: continue
        for p in PERM:
            for q in PERM: lab[key(d,A[:,p],B[:,q])]=len(reps)
        reps.append((A,B))
    assert set(lab)==set(T)
    m=len(reps); f=[[d*int((A[:,p]==B).all(1).sum()) for p in PERM] for A,B in reps]
    # composition: first T' (A->B) then permutation then T (B->C)
    tab=[[None]*m for _ in range(m)]
    from collections import defaultdict
    full=[]
    for A,B in reps:
        s=np.arange(d); full.append((np.concatenate([(A+x)%d for x in s]),np.concatenate([(B+x)%d for x in s])))
    code=lambda X:X[:,0]*d*d+X[:,1]*d+X[:,2]
    for j in range(m):
        A,B=reps[j]                      # sources with A_3=0 suffice
        for i in range(m):
            C,D_=full[i]; o=np.argsort(code(C),kind='stable'); cs=code(C)[o]; row=[]
            for p in PERM:
                b=code(B[:,p]); l=np.searchsorted(cs,b,'left'); r=np.searchsorted(cs,b,'right')
                cnt=r-l; idx=np.repeat(np.arange(len(b)),cnt); off=np.concatenate([np.arange(a,e) for a,e in zip(l,r)]) if cnt.sum() else np.array([],int)
                tgt=D_[o[off]]; src=A[idx]
                u=np.unique(np.c_[src,tgt],axis=0,return_counts=True); mu=set(u[1].tolist()); assert len(mu)==1
                row.append((lab[key(d,u[0][:,:3],u[0][:,3:])],mu.pop()))
            tab[i][j]=row                # E_i E_j = 1/6 sum_p mu^n E_lab
    return m,f,tab
def dims(d,n,S=None):
    m,f,tab=S or setup(d); mp.mp.dps=60+int(6*n*np.log10(d))
    tr=[mp.mpf(sum(x**n for x in g))/6 for g in f]
    L=[]
    for i in range(m):
        X=mp.zeros(m,m)
        for j in range(m):
            for c,mu in tab[i][j]: X[c,j]+=mp.mpf(mu)**n/6
        L.append(X)
    comm=max(abs(x) for i in range(m) for j in range(i) for x in (L[i]*L[j]-L[j]*L[i])/(mp.mpf(d)**(3*n)))
    # generic element, normalized; idempotents from eigenvectors of left multiplication (algebra commutative)
    G=mp.zeros(m,m); rng=np.random.default_rng(1)
    for i in range(m): G+=L[i]*mp.mpf(float(rng.uniform(.5,1.5)))/max(1,mp.sqrt(sum(x*x for x in L[i])))
    w,R=mp.eig(G); one=mp.matrix(m,1)
    idn=[i for i in range(m) if max(f[i])==d**3][0]; one[idn]=1
    co=mp.lu_solve(R,one); out=[]
    for k in range(m):
        t=sum(co[k]*R[i,k]*tr[i] for i in range(m)); out.append(mp.re(t))
    return comm,sorted(out)
if __name__=="__main__":
    for d in eval(sys.argv[1]):
        S=setup(d); q=factorp=[p for p in range(2,d+1) if d%p==0][0]
        for n in eval(sys.argv[2]):
            c,o=dims(d,n,S); D=d**n; r=[mp.nint(x) for x in o]; err=max(abs(x-y) for x,y in zip(o,r))
            print(f"d={d} n={n} commutator {mp.nstr(c,2)} integrality {mp.nstr(err,2)} sum ok {sum(r)==D*(D+1)*(D+2)//6} 2*min dim {int(2*r[0])} p^2n-1 {q**(2*n)-1} D {D} ratios to D:",[mp.nstr(x/D,6) for x in r[:4]],flush=True)
