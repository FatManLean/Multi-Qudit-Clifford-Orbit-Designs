"""Direct check of the flattening bounds. For d=pq and n particles build all invariant sextics as operators X on Sym^3,
split into quartic part / class S sextics / class O, and compute the exact largest relative flattening in every charge sector.
Real tensor T <-> X: ||T||^2 = 20 c^2||X||^2, sectors as derived by counting slot placements:
 a=1: 10; a=2 charge0: 12, charge2: 4; a=3 charge3: 1, charge1: 9   (times c^2 * lambda_max).
  python3 -B flattening2.py 3 5 1 6     p q n and the number of random combinations; p odd, needs NumPy and SciPy"""
import os, sys, itertools, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from verify import family
PERM=list(itertools.permutations(range(3)))
p,q,n=map(int,sys.argv[1:4]); d=p*q; D=d**n
crt=np.array([(x%p)*q+x%q for x in range(d)])
def pairs(T,dd):
    w=np.array(sorted(T)); return ((w[None]+np.arange(dd)[:,None,None])%dd).reshape(-1,6)
def power(P1,dd):                     # n-fold product, rows of 6 indices in Z_dd^n
    R=P1
    for _ in range(n-1): R=(R[:,None,:]*dd+P1[None,:,:]).reshape(-1,6)
    return R
def comp(R):                          # Pi r Pi as sparse; R columns in(0:3) out(3:6)
    r=[];c=[]
    for s in PERM:
        for t in PERM:
            r.append((R[:,3+s[0]]*D+R[:,3+s[1]])*D+R[:,3+s[2]]); c.append((R[:,t[0]]*D+R[:,t[1]])*D+R[:,t[2]])
    r=np.concatenate(r);c=np.concatenate(c)
    return sp.csr_matrix((np.full(len(r),1/36.),(r,c)),shape=(D**3,D**3))
def dedupe(L):
    out=[];sig=[]
    for X in L:
        if not any(abs(X.nnz-Y.nnz)==0 and abs(X-Y).max()<1e-12 for Y in out): out.append(X)
    return out
def ip(X,Y): return X.multiply(Y).sum()
# order of A,B digits: a particle index is a*q+b; for n particles the index is the base-d number of these digits
G=dedupe([comp(power(crt[pairs(T,d)],d)) for T in family(d)])
def HR(T,pi):
    a=pairs(T,p); b=np.array(list(itertools.product(range(q),repeat=3))); bo=b[:,list(pi)]
    return (a[:,None,:]*q+np.concatenate([b,bo],1)[None]).reshape(-1,6)
H=dedupe([comp(power(HR(T,pi),d)) for T in family(p) for pi in PERM])
swA=[comp(power((np.array(list(itertools.product(range(p),repeat=3)))[:,None,:].repeat(q**3,1)[:,:,[0,1,2,1,0,2]]*q+
        np.array(list(itertools.product(range(q),repeat=3)))[None][:,:,[0,1,2,0,1,2]]).reshape(-1,6),d))]
Id=[comp(np.stack(np.unravel_index(np.arange(D**3),(D,)*3),1)[:,[0,1,2,0,1,2]])]
def gs(basis,X):
    for B in basis: X=X-ip(B,X)*B
    for B in basis: X=X-ip(B,X)*B
    return X
def extend(basis,L):
    new=[]
    for X in L:
        n0=ip(X,X); Y=gs(basis+new,X)
        if ip(Y,Y)>1e-9*n0: new.append(Y/np.sqrt(ip(Y,Y)))
    return new
low=extend([],Id+swA); S=extend(low,H); O=extend(low+S,G)
print(f"d={d} n={n}: distinct G-compressions {len(G)}, H-compressions {len(H)}, lower part {len(low)}, S sextics {len(S)}, O sextics {len(O)}",flush=True)
def top(X,left):
    """X[(i1,i2,i3),(j1,j2,j3)]; left = legs kept on the small side, e.g. 'i1j1'"""
    C=X.tocoo(); I=[C.row//(D*D),C.row//D%D,C.row%D,C.col//(D*D),C.col//D%D,C.col%D]
    rest=[k for k in range(6) if k not in left]; a=np.zeros(C.nnz,np.int64); b=np.zeros(C.nnz,np.int64)
    for k in left: a=a*D+I[k]
    for k in rest: b=b*D+I[k]
    ua,ia=np.unique(a,return_inverse=True); ub,ib=np.unique(b,return_inverse=True)
    M=sp.csr_matrix((C.data,(ia,ib)),shape=(len(ua),len(ub)))
    K=M@M.T if M.shape[0]<=M.shape[1] else M.T@M
    if K.shape[0]<400: return np.linalg.eigvalsh(K.toarray())[-1]
    return eigsh(K,k=1,which='LA',return_eigenvectors=False,tol=1e-8)[0]
def ratios(X):
    N=20*ip(X,X)
    return dict(a1=10*top(X,[0])/N,c0=12*top(X,[0,3])/N,c2=4*top(X,[0,1])/N,c3=1*top(X,[0,1,2])/N,c1=9*top(X,[0,1,3])/N)
rng=np.random.default_rng(1)
def worst(L,extra):
    best={}
    for t in range(len(L)+extra):
        if t<len(L): X=L[t]
        else:
            v=rng.normal(size=len(L)); X=sum(a*Y for a,Y in zip(v,L))
        for k,v in ratios(X).items(): best[k]=max(best.get(k,0),v)
    return best
RS=p**(2*n)-1; RO=min(q**(2*n)-1,2*D)
if p==3: RO=min(RO,(3**n-1)*q**n)
for nm,L,R in (("S",S,RS),("O",O,RO)):
    w=worst(L,int(sys.argv[4])); m=max(w.values())
    print(f"  class {nm}: largest squared flattening {m:.5f} vs bound 1/R = {1/R:.5f}  {'ok' if m<=1/R+1e-9 else 'VIOLATED'}  by sector",{k:round(float(v),5) for k,v in w.items()},flush=True)
