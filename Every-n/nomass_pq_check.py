"""Numerical check of the lemma on the order-p sector for d = p q, n = 1, in the basis C^d = C^p (x) C^q, |x> -> |x mod p>|x mod q>.
The invariant operators on three copies, compressed to the symmetric cube, are split into the span of those invariant under
(Clifford group of Z_p) x U(q) and its orthogonal complement.  For each part, measure the (ket 1, bra 1) flattening in the
order-p sector  span{Y (x) 1 : tr Y = 0}, relative to the norm of the whole operator.
  python3 -B nomass_pq_check.py 10 15 21 35"""
import sys, itertools, numpy as np, scipy.sparse as sp
from verify import family
PERM=list(itertools.permutations(range(3)))
def compress(entries,d):
    """entries: arrays (out triple, in triple) of CRT indices -> sparse Pi r Pi on (C^d)^(x)3"""
    o,i=entries; rows=[];cols=[]
    for s in PERM:
        for t in PERM:
            rows.append(o[:,s[0]]*d*d+o[:,s[1]]*d+o[:,s[2]]); cols.append(i[:,t[0]]*d*d+i[:,t[1]]*d+i[:,t[2]])
    r=np.concatenate(rows); c=np.concatenate(cols)
    return sp.csr_matrix((np.full(len(r),1/36),(r,c)),shape=(d**3,d**3))
def test_entries(T,d,crt):
    w=np.array(sorted(T)); sh=np.arange(d)
    full=(w[None,:,:]+sh[:,None,None])%d; full=full.reshape(-1,6)
    return crt[full[:,3:]],crt[full[:,:3]]
def AU_entries(T,p,q,pi):
    w=np.array(sorted(T)); sh=np.arange(p)
    full=((w[None,:,:]+sh[:,None,None])%p).reshape(-1,6)
    b=np.array(list(itertools.product(range(q),repeat=3)))
    aout=np.repeat(full[:,3:],len(b),0); ain=np.repeat(full[:,:3],len(b),0)
    bin_=np.tile(b,(len(full),1)); bout=np.empty_like(bin_)
    for k in range(3): bout[:,pi[k]]=bin_[:,k]
    return aout*q+bout, ain*q+bin_
def dedupe(ops):
    out=[]
    for Y in ops:
        if not any(abs(Y-Z).sum()<1e-12 for Z in out): out.append(Y)
    return out
def orderp_weight(Y,p,q):
    d=p*q; Yc=Y.tocoo(); o,i,v=Yc.row,Yc.col,Yc.data
    o1,orest=o//(d*d),o%(d*d); i1,irest=i//(d*d),i%(d*d)
    m=(o1%q)==(i1%q); a,ap=o1[m]//q,i1[m]//q
    key=((a*p+ap)*d*d+orest[m])*d*d+irest[m]
    u,inv=np.unique(key,return_inverse=True); S=np.bincount(inv,weights=v[m])
    w=(S**2).sum()/q
    diag=(u//(d**4))%(p+1)==0                      # a == ap  <=>  a*p+ap is a multiple of p+1
    rk=u[diag]%(d**4); u2,inv2=np.unique(rk,return_inverse=True); T=np.bincount(inv2,weights=S[diag])
    return w-(T**2).sum()/(p*q)
for d in map(int,sys.argv[1:]):
    p=min(f for f in range(2,d) if d%f==0); q=d//p
    crt=np.array([(x%p)*q+x%q for x in range(d)])
    tests=dedupe([compress(test_entries(T,d,crt),d) for T in family(d)])
    au=dedupe([compress(AU_entries(T,p,q,pi),d) for T in family(p) for pi in PERM])
    G=np.array([[(X.multiply(Z)).sum() for Z in au] for X in au]); ev,U=np.linalg.eigh(G); keep=ev>1e-10*ev.max()
    basis=[sum(U[j,k]/np.sqrt(ev[k])*au[j] for j in range(len(au))) for k in np.where(keep)[0]]
    inv=[];comp=[]
    for Y in tests:
        n2=(Y.multiply(Y)).sum(); Yu=sum((Y.multiply(Bk)).sum()*Bk for Bk in basis); Yc=Y-Yu
        inv.append(orderp_weight(Yu,p,q)/n2); comp.append(orderp_weight(Yc,p,q)/n2)
    print(f"d={d}=({p})({q}): {len(tests)} distinct test compressions, the G_A x U(B) span has dimension {int(keep.sum())}; "
          f"order-{p} weight of invariant parts up to {max(inv):.2e}, of complements up to {max(abs(x) for x in comp):.1e}",flush=True)
