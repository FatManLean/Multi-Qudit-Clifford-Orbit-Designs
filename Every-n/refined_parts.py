"""Exact sector shares for d = c_A c_B with gcd(c_A, c_B) = 1 and any n (Section 9 of Every-n.pdf).
The inner product x_s of two tests factorises over particles and over the two coprime parts, so the Gram matrices of the
compressions Pi r_T^n Pi in each sector are sums over permutation pairs of products of small tables, one per part.
Classes are defined by exact kernels: class 0 = invariant harmonic forms with weight in some sector of levels[0], class 1 =
forms with no weight there but some in levels[1], and so on.  Integer and rational arithmetic throughout; every share is
certified by an exact positive-definiteness test."""
import itertools, numpy as np, scipy.sparse as sp
from fractions import Fraction as Fr
from math import gcd
from verify import family
PERM=list(itertools.permutations(range(3)))
G36=[(s,t) for s in PERM for t in PERM]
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
def full(T,c): return frozenset(tuple((v+x)%c for v in w) for w in T for x in range(c))
def act(T,s,t): return frozenset(tuple(w[i] for i in s)+tuple(w[3+i] for i in t) for w in T)
def tr(T): return frozenset(w[3:]+w[:3] for w in T)
class Part:
    def __init__(self,c):
        self.c=c; F=[full(T,c) for T in family(c)]; self.F=F; idx={T:i for i,T in enumerate(F)}; assert len(idx)==len(F)
        self.g=np.array([[idx[act(T,s,t)] for (s,t) in G36] for T in F]); self.tr=np.array([idx[tr(T)] for T in F])
        self.low=[frozenset((i,j) for i in range(3) for j in range(3) if all(w[i]==w[3+j] for w in T)) for T in F]
        self.divs=divisors(c); m=len(F)
        a1=np.arange(c*c)//c; de=np.arange(c*c)%c
        Ks=np.array([(de[:,None]==de[None,:])&(de[:,None]%(c//s)==0)&((a1[:,None]-a1[None,:])%s==0) for s in self.divs],dtype=np.int64)
        def Q(T):
            T=np.array(sorted(T)); key=((T[:,1]*c+T[:,2])*c+T[:,4])*c+T[:,5]; col=T[:,0]*c+(T[:,3]-T[:,0])%c
            return sp.csr_matrix((np.ones(len(T),dtype=np.int64),(key,col)),shape=(c**4,c*c))
        Qs=[Q(T) for T in F]; QT=[q.T.tocsr() for q in Qs]
        Y=np.zeros((m,m,len(self.divs)),dtype=np.int64)
        for u in range(m):
            for v in range(u,m):
                M=(QT[u]@Qs[v]).toarray(); Y[u,v]=(Ks*M[None]).sum((1,2)); Y[v,u]=Y[u,v]
        self.Y=Y
class Split:
    """d = cA * cB; tests are pairs (uA, uB)"""
    def __init__(self,cA,cB):
        assert gcd(cA,cB)==1
        self.A=Part(cA); self.B=Part(cB); self.d=cA*cB; A,B=self.A,self.B
        seen=set(); reps=[]
        for ua in range(len(A.F)):
            for ub in range(len(B.F)):
                key=min(zip(A.g[ua],B.g[ub]))
                if key not in seen: seen.add(key); reps.append((ua,ub))
        self.reps=reps; self.allr=reps+[(A.tr[a],B.tr[b]) for a,b in reps]
        self.lower=[bool(A.low[a]&B.low[b]) for a,b in self.allr]; self.Sflag=[bool(B.low[b]) for a,b in self.allr]
        # divisor pairs
        self.divs=divisors(self.d); self.pair={s:(A.divs.index(gcd(s,cA)),B.divs.index(gcd(s,cB))) for s in self.divs}
        K=len(self.allr); self.Z={}
        UA=[A.g[a] for a,b in self.allr]; UB=[B.g[b] for a,b in self.allr]
        for s in self.divs:
            ia,ib=self.pair[s]; Zs=np.zeros((K,K,36,36),dtype=object)
            YA=A.Y[:,:,ia]; YB=B.Y[:,:,ib]
            for x in range(K):
                for y in range(K):
                    Zs[x,y]=YA[np.ix_(UA[x],UA[y])]*YB[np.ix_(UB[x],UB[y])]
            self.Z[s]=Zs
    def gram(self,n):
        """integer matrices I_t[a][b] = 1296 d^n <P_{|t} Y_a, Y_b> = t^n sum_{i,j} count^n, then Moebius to exact orders"""
        K=len(self.allr); P={}
        for t in self.divs:
            M=[[0]*K for _ in range(K)]
            for a in range(K):
                for b in range(K):
                    u,cnt=np.unique(self.Z[t][a,b].astype(np.int64),return_counts=True)
                    M[a][b]=t**n*sum(int(x)**n*int(m) for x,m in zip(u,cnt))
            P[t]=M
        return {s:[[sum(mobius(s//t)*P[t][a][b] for t in self.divs if s%t==0) for b in range(K)] for a in range(K)] for s in self.divs}

# ---------------------------------------------------------------- exact linear algebra on integer matrices
def nullspace(A,ncols):
    """integer basis of {x : A x = 0}; A list of integer rows"""
    M=[[Fr(x) for x in r] for r in A]; piv=[]; r=0
    for c in range(ncols):
        p=next((i for i in range(r,len(M)) if M[i][c]!=0),None)
        if p is None: continue
        M[r],M[p]=M[p],M[r]; inv=1/M[r][c]; M[r]=[x*inv for x in M[r]]
        for i in range(len(M)):
            if i!=r and M[i][c]!=0:
                f=M[i][c]; M[i]=[x-f*y for x,y in zip(M[i],M[r])]
        piv.append(c); r+=1
        if r==len(M): break
    free=[c for c in range(ncols) if c not in piv]; out=[]
    for f in free:
        v=[Fr(0)]*ncols; v[f]=Fr(1)
        for i,c in enumerate(piv): v[c]=-M[i][f]
        den=1
        for x in v: den=den*x.denominator//gcd(den,x.denominator)
        out.append([int(x*den) for x in v])
    return out
def quad(B,M):
    """B^T M B for B = list of integer vectors (columns), M integer matrix"""
    MB=[[sum(M[i][k]*b[k] for k in range(len(b)) if b[k]) for i in range(len(M))] for b in B]
    return [[sum(x*y for x,y in zip(B[i],MB[j]) if x) for j in range(len(B))] for i in range(len(B))]
def independent(B,G):
    """subset of the columns B that is a basis of their span modulo the null space of G (exact Bareiss on the Gram)"""
    keep=[]
    for b in B:
        T=keep+[b]; Gm=quad(T,G)
        if det_pos(Gm): keep=T
    return keep
def det_pos(M):
    """True iff the symmetric integer matrix M is positive definite (Bareiss: all leading pivots > 0)"""
    A=[r[:] for r in M]; n=len(A); prev=1
    for k in range(n):
        if A[k][k]<=0: return False
        for i in range(k+1,n):
            for j in range(k+1,n):
                A[i][j]=(A[i][j]*A[k][k]-A[i][k]*A[k][j])//prev
        prev=A[k][k]
    return True
def lam_up(W,G,digits=8):
    """certified mu >= largest eigenvalue of (W, G), G positive definite: mu G - W checked positive definite exactly"""
    if all(x==0 for r in W for x in r): return Fr(0)
    import mpmath as mp
    mp.mp.dps=80; Gm=mp.matrix([[mp.mpf(x) for x in r] for r in G]); Wm=mp.matrix([[mp.mpf(x) for x in r] for r in W])
    L=mp.cholesky(Gm); Li=mp.inverse(L); est=float(max(mp.eigsy(Li*Wm*Li.T,eigvals_only=True)))
    mu=Fr(max(est,1e-30)*(1+1e-7)).limit_denominator(10**digits) or Fr(1,10**digits)
    while not det_pos([[mu.numerator*G[i][j]-mu.denominator*W[i][j] for j in range(len(G))] for i in range(len(G))]):
        mu=mu*Fr(1001,1000)+Fr(1,10**(digits+30))
    return mu

def _nullq(M,ncols):
    M=[r[:] for r in M]; piv=[]; r=0
    for c in range(ncols):
        p=next((i for i in range(r,len(M)) if M[i][c]!=0),None)
        if p is None: continue
        M[r],M[p]=M[p],M[r]; inv=1/M[r][c]; M[r]=[x*inv for x in M[r]]
        for i in range(len(M)):
            if i!=r and M[i][c]!=0:
                f=M[i][c]; M[i]=[x-f*y for x,y in zip(M[i],M[r])]
        piv.append(c); r+=1
        if r==len(M): break
    out=[]
    for f in [c for c in range(ncols) if c not in piv]:
        v=[Fr(0)]*ncols; v[f]=Fr(1)
        for i,c in enumerate(piv): v[c]=-M[i][f]
        out.append(v)
    return out
def _lam_q(W,N):
    """certified upper bound for the largest eigenvalue of N^-1/2 W N^-1/2 (N diagonal, orthogonal basis): rational version"""
    den=1
    for r in W:
        for x in r: den=den*Fr(x).denominator//gcd(den,Fr(x).denominator)
    for x in N: den=den*Fr(x).denominator//gcd(den,Fr(x).denominator)
    Wi=[[int(Fr(x)*den) for x in r] for r in W]; Gi=[[int(Fr(N[i])*den) if i==j else 0 for j in range(len(N))] for i in range(len(N))]
    return lam_up(Wi,Gi)

def classes_multi(S,n,levels):
    """classes by successive exact kernels: class 0 = forms seeing some sector of levels[0], class 1 = forms seeing none of
    levels[0] but some of levels[1], ..., last class = forms seeing none of the listed sectors.  Sextics only."""
    sec=S.gram(n); K=len(S.allr); h=K//2; nc=len(levels)+1
    def par(M,sg): return [[M[a][b]+sg*M[a][b+h]+sg*M[a+h][b]+M[a+h][b+h] for b in range(h)] for a in range(h)]
    tot=[[sum(M[a][b] for M in sec.values()) for b in range(K)] for a in range(K)]
    out=[{'count':0,'frac':{}} for _ in range(nc)]
    def comb(cs,Bs): return [[sum(c[j]*Bs[j][i] for j in range(len(Bs))) for i in range(h)] for c in cs]
    for sg in (1,-1):
        G=par(tot,sg); Ws={s:par(M,sg) for s,M in sec.items()}
        low=[a for a in range(h) if S.lower[a] or S.lower[a+h]]
        cur=independent(nullspace([G[l] for l in low],h) if low else [[int(i==j) for i in range(h)] for j in range(h)],G)
        excl=[]; parts=[]
        for lev in levels:
            excl=excl+list(lev)
            if not cur: parts.append([]); continue
            ker=independent(comb(nullspace([r for s in lev for r in quad(cur,Ws[s])],len(cur)),cur),G)
            if ker:
                M=[[sum(kv[i]*G[i][k] for i in range(h) if kv[i]) for k in range(h)] for kv in ker]
                cpl=independent(comb(nullspace([[sum(M[r][k]*cv[k] for k in range(h)) for cv in cur] for r in range(len(ker))],len(cur)),cur),G)
            else: cpl=cur
            parts.append(cpl); cur=ker
        parts.append(cur)
        for ci,B in enumerate(parts):
            if not B: continue
            Gm=quad(B,G); out[ci]['count']+=len(B); forb=[s for lev in levels[:ci] for s in lev]
            for s,W in Ws.items():
                Wm=quad(B,W)
                if s==1 or s in forb:
                    assert all(x==0 for r in Wm for x in r), (ci,s,"weight where none is allowed"); continue
                f=lam_up(Wm,Gm); out[ci]['frac'][s]=max(out[ci]['frac'].get(s,Fr(0)),f)
    for o in out:
        for s in S.divs:
            if s>1: o['frac'].setdefault(s,Fr(0))
    return out
def quartics_multi(d,n,levels):
    """quartics split the same way (weights are rank one per sector)"""
    divs=divisors(d); D=d**n; keys=sorted(set(min(e,d//e) for e in divs))
    def bvec(e):
        b={f:Fr(0) for f in divs}; b[e]+=Fr(1,2); b[d//e]+=Fr(1,2)*Fr((d//e)**(2*n),D); return b
    Sv=lambda b,s:sum(b[f] for f in divs if (d//s)%f==0)
    ip=lambda b,c:sum(order_count(d,n,s)*Sv(b,s)*Sv(c,s) for s in divs)
    one=bvec(1); H=[]
    for e in keys:
        if e==1: continue
        b=bvec(e); f=ip(one,b)/ip(one,one); b={k:b[k]-f*one[k] for k in divs}
        for hh,nh in H:
            f=ip(hh,b)/nh; b={k:b[k]-f*hh[k] for k in divs}
        if ip(b,b)>0: H.append((b,ip(b,b)))
    def span_orth(vecs):
        O=[]
        for b in vecs:
            b=dict(b)
            for o,no in O:
                f=ip(o,b)/no; b={k:b[k]-f*o[k] for k in divs}
            if ip(b,b)>0: O.append((b,ip(b,b)))
        return O
    combo=lambda c,Bs:{k:sum(ci*hh[k] for ci,(hh,_) in zip(c,Bs)) for k in divs}
    cur=H; parts=[]
    for lev in levels:
        if not cur: parts.append([]); continue
        ker=span_orth([combo(c,cur) for c in _nullq([[Sv(hh,s) for hh,_ in cur] for s in lev],len(cur))])
        cpl=[]
        for hh,_ in cur:
            b=dict(hh)
            for o,no in ker+cpl:
                f=ip(o,b)/no; b={k:b[k]-f*o[k] for k in divs}
            if ip(b,b)>0: cpl.append((b,ip(b,b)))
        parts.append(cpl); cur=ker
    parts.append(cur); out=[]
    for ci,Bs in enumerate(parts):
        fr={}; forb=[s for lev in levels[:ci] for s in lev]
        for s in divs:
            if s==1: continue
            W=[[order_count(d,n,s)*Sv(u,s)*Sv(v,s) for v,_ in Bs] for u,_ in Bs]
            if s in forb: assert all(x==0 for r in W for x in r); fr[s]=Fr(0); continue
            fr[s]=_lam_q(W,[nb for _,nb in Bs]) if Bs else Fr(0)
        out.append(dict(count=len(Bs),frac=fr))
    return out
