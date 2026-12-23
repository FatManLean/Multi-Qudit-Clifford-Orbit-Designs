# Psi = sum_r c_r phi_r^{(x)n}, c_r = +-1.  numba kernel for g and gradients.
import sys,time,pickle,numpy as np
from numba import njit
from tests import *
@njit(cache=True,fastmath=True)
def kern(ix,P,g,dg):
    m=ix.shape[0]; R=P.shape[0]; K=R**6; g[:]=0; dg[:]=0
    v=np.empty(6); pre=np.empty(7); suf=np.empty(7)
    for c in range(K):
        r=np.empty(6,np.int64); q=c
        for k in range(6): r[k]=q%R; q//=R
        s=0.
        for a in range(m):
            for k in range(6): v[k]=P[r[k],ix[a,k]]
            pre[0]=1.; suf[6]=1.
            for k in range(6): pre[k+1]=pre[k]*v[k]
            for k in range(5,-1,-1): suf[k]=suf[k+1]*v[k]
            s+=pre[6]
            for k in range(6): dg[c,r[k],ix[a,k]]+=pre[k]*suf[k+1]
        g[c]=s
class S3:
    def __init__(s,d,R=2):
        s.d,s.R=d,R; s.N,Rp,F=classes(d); sh=np.arange(d)
        s.c=[i for i in range(len(Rp)) if max(F[i])!=d**3]; s.F=[F[i] for i in s.c]
        s.idx=[np.concatenate([np.concatenate([(Rp[i][0]+x)%d,(Rp[i][1]+x)%d],1) for x in sh]).astype(np.int64) for i in s.c]
    def FJ(s,P,sg,n):
        R,d=s.R,s.d; K=R**6; G0=P@P.T; C=np.outer(sg,sg)
        nn=(C*G0**n).sum(); dn=2*n*(C*G0**(n-1))@P
        co=np.ones(K)
        for c in range(K):
            q=c
            for k in range(6): co[c]*=sg[q%R]; q//=R
        g=np.empty(K); dg=np.empty((K,R,d)); r=[];J=[]
        for i,ix in enumerate(s.idx):
            kern(ix,P,g,dg); tau=float(target(d,s.F[i],n))
            t=(co*g**n).sum(); gr=np.tensordot(co*n*g**(n-1),dg,1)
            r.append(t/nn**3/tau-1); J.append((gr/nn**3-3*t/nn**4*dn).ravel()/tau)
        return np.array(r),np.array(J),nn
def solve(S,n,sg,P,iters=100,tol=1e-11):
    d,R=S.d,S.R; r,J,nn=S.FJ(P,sg,n)
    if nn<=0: return np.inf,P,None
    f=np.linalg.norm(r); lam=1e-2
    for it in range(iters):
        A=J@J.T; dx=-J.T@np.linalg.solve(A+lam*np.trace(A)/len(A)*np.eye(len(A)),r); q=np.abs(dx).max()
        if not np.isfinite(q): return np.inf,P,None
        if q>.2: dx*=.2/q
        Pn=P+dx.reshape(R,d); rn,Jn,nn=S.FJ(Pn,sg,n)
        fn=np.linalg.norm(rn) if nn>0 else np.inf
        if fn<f:
            sc=nn**(-1/(2*n)); P=Pn*sc; r=rn; J=Jn/sc; f=fn; lam=max(lam/6,1e-14)
        else: lam*=5
        if f<tol or lam>1e8 or (it>40 and f>1): break
    return f,P,np.linalg.svd(J,compute_uv=False)
if __name__=="__main__":
    d=int(sys.argv[1]); hi=int(sys.argv[2]); lim=float(sys.argv[3]); S=S3(d)
    print("d",d,"equations",len(S.c),"unknowns",2*d,flush=True); sol={}; t0=time.time()
    for n in range(2,hi+1):
        ok=False
        cont=[(s,p) for m in (n-2,n-1,n-3) if m in sol for (s,p) in [sol[m][:2]]]
        for k in range(200):
            if k<len(cont): sg,P=cont[k]
            else:
                rng=np.random.default_rng(991*n+k); sg=np.array([1.,-1.]) if k%3 else np.array([1.,1.]); P=rng.normal(size=(2,d))/np.sqrt(d)
                if k%2: P=np.abs(P)
            f,P,sv=solve(S,n,sg,P)
            if f<1e-10: ok=True;break
            if time.time()-t0>lim: break
        if ok: sol[n]=(sg,P); print(n,"OK sign",int(sg[1]),f"res {f:.0e} cond {sv[0]/sv[-1]:.0e} max {np.abs(P).max():.2f} try {k+1} {time.time()-t0:.0f}s",flush=True)
        else: print(n,"FAILED",flush=True)
        pickle.dump(sol,open(f"s3_{d}.pkl","wb"))
        if time.time()-t0>lim: break
