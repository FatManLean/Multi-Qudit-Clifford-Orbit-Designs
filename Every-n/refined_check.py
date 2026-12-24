"""Brute-force check of the product formula of refined_sectors.py: for d = 12, n = 1, d = 4, n = 2 and d = 2, n = 3, build the compressed
operators Pi r_T^n Pi, project the (ket 1, bra 1) flattening onto the span of the W_v of each exact order, and compare the
Gram matrices with the formula.  Needs NumPy and SciPy, a few minutes.   python3 -B refined_check.py"""
import itertools, numpy as np, scipy.sparse as sp
from fractions import Fraction as Fr
import refined_sectors as RS
def brute(d,n):
    C,allr=RS.counts(d); sec,_=RS._sec(d,n); D=d**n; K=len(allr)
    def comp(T):
        R=np.array(T)
        for _ in range(n-1): R=(R[:,None,:]*d+np.array(T)[None,:,:]).reshape(-1,6)
        r=[];c=[]
        for s in RS.PERM:
            for t in RS.PERM:
                r.append((R[:,3+s[0]]*D+R[:,3+s[1]])*D+R[:,3+s[2]]); c.append((R[:,t[0]]*D+R[:,t[1]])*D+R[:,t[2]])
        r=np.concatenate(r); c=np.concatenate(c)
        return sp.csr_matrix((np.full(len(r),1/36.),(r,c)),shape=(D**3,D**3)).tocoo()
    Ys=[comp(T) for T in allr]
    # order of each label v = (a,b) in Z_d^{2n}, via per-particle orders
    def order(a,b):
        o=1
        for x in list(np.unravel_index(a,(d,)*n))+list(np.unravel_index(b,(d,)*n)):
            o=np.lcm(o,d//np.gcd(int(x),d))
        return o
    digits=lambda x:np.array(np.unravel_index(x,(d,)*n)).T
    def coeffs(Y):   # c[v][rest] = tr_1(W_v^dagger Y): entries out (i1,..) in (j1,..)
        i1=Y.row//(D*D); j1=Y.col//(D*D); rest=(Y.row%(D*D))*(D*D)+Y.col%(D*D)
        shift=np.array([np.ravel_multi_index(tuple((digits(i1)-digits(j1))[k]%d),(d,)*n) for k in range(len(i1))]) if n>1 else (i1-j1)%d
        return i1,j1,rest,shift,Y.data
    data=[coeffs(Y) for Y in Ys]; om=np.exp(2j*np.pi/d)
    grp=[{a:(i1[shift==a],rest[shift==a],val[shift==a]) for a in np.unique(shift)} for (i1,j1,rest,shift,val) in [(dd[1],dd[1],dd[2],dd[3],dd[4]) for dd in data]]
    res={s:np.zeros((K,K)) for s in RS.divisors(d) if s>1}
    for a in range(D):
        for b in range(D):
            s=order(a,b)
            if s==1: continue
            bd=digits(np.array([b]))[0]; V=np.zeros((K,D**4),complex)
            for x in range(K):
                if a in grp[x]:
                    j1,rest,val=grp[x][a]; V[x]=np.bincount(rest,weights=val*np.cos(2*np.pi*((digits(j1)@bd)%d)/d),minlength=D**4)-1j*np.bincount(rest,weights=val*np.sin(2*np.pi*((digits(j1)@bd)%d)/d),minlength=D**4)
            res[s]+=np.real(V@V.conj().T)/D
    worst=0
    for s,G in res.items():
        F=np.array([[float(x) for x in r] for r in sec[s]]); worst=max(worst,np.abs(G-F).max()/max(1,np.abs(F).max()))
    print(f"d={d} n={n}: {K} operators, sectors {sorted(res)}; largest relative difference brute force vs formula {worst:.1e}",flush=True)
    return worst
w=max(brute(12,1),brute(4,2),brute(2,3))
print("MATCH" if w<1e-9 else "MISMATCH")
