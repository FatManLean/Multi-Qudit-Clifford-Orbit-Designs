"""Search for states Psi = sum_{s<=S} c_s a_s^(1) x ... x a_s^(n), with product terms over all particles, then certify exactly.
   python3 find_spread.py d n S seconds seed out.json
S can also be a list such as 3:3+3:2, a product of blocks: 3 terms over 3 particles times 3 terms over 2 particles.
Levenberg-Marquardt from random starts, inner loop in spread_fj.cpp, single precision until the residual is small.  It is patient:
a start is given up only when 80 accepted steps gain less than 7 percent."""
import sys,os,time,ctypes,subprocess,json; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'..')); sys.path.insert(0,os.path.join(HERE,'..','..','Prime-Powers','search'))
from fastblk import *
SO=os.path.join(HERE,'spread_fj.so')
if not os.path.exists(SO): subprocess.run(['g++','-O3','-march=native','-ffast-math','-shared','-fPIC','-o',SO,os.path.join(HERE,'spread_fj.cpp')],check=True)
_l=ctypes.CDLL(SO); _p=lambda x:x.ctypes.data_as(ctypes.c_void_p)
class FC(FS):
    single=False
    def __init__(s,d): super().__init__(d); s.ix=[np.ascontiguousarray(i,dtype=np.int32) for i in s.idx]
    def FJ(s,bl,lt,lim=None):
        d=s.d; r=-lt.copy(); JJ=[]; gm,gg=(_l.gmatf,_l.ggradf) if s.single else (_l.gmat,_l.ggrad)
        for pw,c,fac in bl:
            S=len(c); CC=np.outer(c,c); G=[a@a.T for _,a in fac]; F=len(fac); nn=(CC*np.prod(G,0)).sum()
            if nn<=0: return None
            c3=np.einsum('i,j,k->ijk',c,c,c).ravel(); co=np.outer(c3,c3); one=np.ones_like
            dn=[2*(CC*np.prod([G[j] for j in range(F) if j!=i]+[one(CC)],0))@fac[i][1] for i in range(F)]; Jb=[np.empty((s.m,S*d)) for _ in fac]; A=[np.ascontiguousarray(a) for _,a in fac]
            for t,ix in enumerate(s.ix):
                N=len(ix); g=[]
                for a in A: q=np.empty((S**3,S**3)); gm(N,_p(ix),d,S,_p(a),_p(q)); g.append(q)
                v=(co*np.prod(g,0)).sum()
                if v<=0: return None
                r[t]+=pw*np.log(v/nn**3)
                for i in range(F): w=np.ascontiguousarray(co*np.prod([g[j] for j in range(F) if j!=i]+[one(co)],0)); gr=np.empty((S,d)); gg(N,_p(ix),d,S,_p(A[i]),_p(w),_p(gr)); Jb[i][t]=pw*(gr/v-3*dn[i]/nn).ravel()
            JJ+=Jb
        return r,np.concatenate(JJ,1)
def solve(B,bl,lt,log=''):
    B.single=True; bl=step(bl,np.zeros(sum(a.size for _,_,f in bl for _,a in f)),B.d); o=B.FJ(bl,lt)
    if o is None: return np.inf,bl
    r,J=o; f=np.linalg.norm(r); lam=1e-2; hist=[f]; t=time.time()
    for it in range(1,6000):
        A=J@J.T; dx=-J.T@np.linalg.solve(A+lam*np.trace(A)/len(A)*np.eye(len(A)),r); q=abs(dx).max(); dx*=min(1,.3/q); bn=step(bl,dx,B.d); o=B.FJ(bn,lt); fn=np.linalg.norm(o[0]) if o is not None else np.inf
        if fn<f: bl=bn; r,J=o; f=fn; lam=max(lam/4,1e-13); hist.append(f)
        else: lam*=3
        if B.single and f<2e-3: B.single=False; r,J=B.FJ(bl,lt); f=np.linalg.norm(r); lam=min(lam,1e-3)
        if (f<1e-6 and not B.single) or lam>1e9 or (len(hist)>80 and hist[-1]>.93*hist[-80]): break
        if it%60==0: print(f"      {log} it {it} residual {f:.2e} {time.time()-t:.0f}s",flush=True)
    return f,bl
if __name__=="__main__":
    import verify as V, refine_blocks as RF
    from cont2 import newton,relax
    d,n=map(int,sys.argv[1:3]); sh=[tuple(map(int,(x+':%d'%n).split(':')[:2])) for x in sys.argv[3].split('+')]; assert sum(F for S,F in sh)==n; lim=float(sys.argv[4]); sd=int(sys.argv[5]); out=sys.argv[6]; B=FC(d); lt=B.lt(n); t0=time.time(); k=0
    while time.time()-t0<lim:
        rng=np.random.default_rng(100*sd+k); k+=1; bl=[]
        for S,F in sh:
            c=np.ones(S)
            if S>1 and rng.random()<.6: c[rng.integers(S)]=-1
            bl.append((1,c,[(1,rng.normal(size=(S,d))/np.sqrt(d)) for _ in range(F)]))
        f,bl=solve(B,bl,lt,f"start {k}"); print(f"   d={d} n={n} blocks {sys.argv[3]} start {k}: residual {f:.1e} {time.time()-t0:.0f}s",flush=True)
        if f>1e-6: continue
        B.single=False; f,bl,J=newton(B,bl,lt)
        if f>1e-10: continue
        pickle.dump(bl,open(f"sol_{d}_{n}.pkl","wb")); b2=relax(B,bl,lt,20); f2,b2,J=newton(B,b2,lt); bl=b2 if f2<1e-10 else bl
        reps=V.representatives(d); r=RF.refine(d,n,bl,reps)
        if V.check(r,reps): L=json.load(open(out)) if os.path.exists(out) else []; json.dump([x for x in L if (x['d'],x['n'])!=(d,n)]+[r],open(out,'w')); break
