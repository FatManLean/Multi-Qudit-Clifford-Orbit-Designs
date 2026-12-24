"""Brute-force check of refined_parts.py for prime powers: for d = 4, 8, 16 and n = 1, build the compressed operators Pi r_T Pi,
project the (ket 1, bra 1) flattening onto the span of the W_v of each exact order, and compare the Gram matrices with the
tables used in Section 9.  Needs NumPy and SciPy.   python3 -B refined_parts_brute.py"""
import sys, numpy as np, scipy.sparse as sp
from refined_parts import Split, PERM, divisors
def run(d):
    S=Split(d,1); sec=S.gram(1); K=len(S.allr); D=d
    fl=[]
    for (a,b) in S.allr:
        R=np.array(sorted(S.A.F[a])); 
        rows=[];cols=[]
        for s in PERM:
            for u in PERM:
                o=R[:,3:][:,list(s)]; i=R[:,:3][:,list(u)]
                rows.append(((o[:,1]*D+o[:,2])*D+i[:,1])*D+i[:,2]); cols.append(((o[:,0]-i[:,0])%D)*D+i[:,0])   # key (rest) ; (shift, input 1)
        rows=np.concatenate(rows); cols=np.concatenate(cols)
        fl.append(sp.csr_matrix((np.full(len(rows),1/36.),(cols,rows)),shape=(D*D,D**4)))
    om=np.exp(-2j*np.pi/D); F=np.array([[om**(b*x) for x in range(D)] for b in range(D)])/np.sqrt(D)
    # coefficient on W_(a,b)/sqrt(D): transform input index -> b for every shift a
    M=sp.block_diag([sp.csr_matrix(F)]*D,format='csr'); C=[M@f for f in fl]
    order=np.array([[D//np.gcd(np.gcd(a,b),D) for b in range(D)] for a in range(D)]).ravel()
    worst=0
    for s in divisors(D):
        idx=np.where(order==s)[0]; sub=[c[idx] for c in C]
        G=np.array([[np.real(x.conj().multiply(y).sum()) for y in sub] for x in sub])
        E=np.array([[float(v) for v in r] for r in sec[s]])/(1296*D); worst=max(worst,abs(G-E).max()/abs(E).max())
        print(f"  d={d} order {s}: {len(idx)} operators, largest relative difference {abs(G-E).max()/abs(E).max():.1e}",flush=True)
    print(f"d={d}: worst {worst:.1e} {'MATCH' if worst<1e-9 else 'MISMATCH'}",flush=True)
    return worst<1e-9
print('ALL MATCH' if all([run(d) for d in (4,8,16)]) else 'MISMATCH')
