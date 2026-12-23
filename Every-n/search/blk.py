"""Psi = tensor product of blocks^power.  block = sum_s c_s  (x)_i  a_{i,s}^{(x) mult_i},  a_{i,s} in R^d, c_s=+-1"""
from sup2 import *
class BS:
    def __init__(s,d):
        s.d=d; b=S3(d,1); s.F=b.F; s.idx=b.idx; s.m=len(b.idx)
    def lt(s,n): return np.log([float(target(s.d,f,n)) for f in s.F])
    def FJ(s,bl,lt):
        d=s.d; r=-lt.copy(); JJ=[]
        for pw,c,fac in bl:
            S=len(c); K=S**6; co=np.array([np.prod([c[(x//S**k)%S] for k in range(6)]) for x in range(K)]); CC=np.outer(c,c)
            G=[a@a.T for _,a in fac]; W=CC*np.prod([g**mu for (mu,_),g in zip(fac,G)],0); nn=W.sum()
            if nn<=0: return None
            dn=[]
            for i,(mu,a) in enumerate(fac):
                o=CC*np.prod([g**mv for j,((mv,_),g) in enumerate(zip(fac,G)) if j!=i]+[np.ones_like(CC)],0); dn.append(2*(mu*o*G[i]**(mu-1))@a)
            Jb=[np.empty((s.m,S*d)) for _ in fac]
            for t_i,ix in enumerate(s.idx):
                gs=[];dg=[]
                for mu,a in fac:
                    g=np.empty(K); h=np.empty((K,S,d)); kern(ix,a,g,h); gs.append(g); dg.append(h)
                t=(co*np.prod([g**mu for (mu,_),g in zip(fac,gs)],0)).sum()
                if t<=0: return None
                r[t_i]+=pw*np.log(t/nn**3)
                for i,(mu,a) in enumerate(fac):
                    o=co*np.prod([g**mv for j,((mv,_),g) in enumerate(zip(fac,gs)) if j!=i]+[np.ones(K)],0)
                    Jb[i][t_i]=pw*(np.tensordot(o*mu*gs[i]**(mu-1),dg[i],1)/t-3*dn[i]/nn).ravel()
            JJ+=Jb
        return r,np.concatenate(JJ,1)
def step(bl,dx,d):
    out=[];p=0
    for pw,c,fac in bl:
        nf=[]
        for mu,a in fac: nf.append((mu,a+dx[p:p+a.size].reshape(a.shape))); p+=a.size
        s=[np.sqrt((a*a).sum()/len(c)) for _,a in nf]           # rescale factors
        out.append((pw,c,[(mu,a/x) for (mu,a),x in zip(nf,s)]))
    return out
def solveb(B,bl,lt,iters=150,tol=1e-11,st_max=15):
    d=B.d; bl=step(bl,np.zeros(sum(a.size for _,_,f in bl for _,a in f)),d); o=B.FJ(bl,lt)
    if o is None: return np.inf,bl,None
    r,J=o; f=np.linalg.norm(r); lam=1e-2; st=0
    for it in range(iters):
        A=J@J.T; dx=-J.T@np.linalg.solve(A+lam*np.trace(A)/len(A)*np.eye(len(A)),r); q=np.abs(dx).max()
        if not np.isfinite(q): break
        if q>.15: dx*=.15/q
        bn=step(bl,dx,d); o=B.FJ(bn,lt)
        if o is not None and np.linalg.norm(o[0])<f:
            fn=np.linalg.norm(o[0]); st=st+1 if fn>.98*f else 0; bl=bn; r,J=o; f=fn; lam=max(lam/6,1e-14)
        else: lam*=5
        if f<tol or lam>1e8 or st>st_max: break
    return f,bl,np.linalg.svd(J,compute_uv=False)
def shape(n,S):
    """factor pattern"""
    return [(n//2,S,[1,1])]+([(1,1,[1])] if n%2 else [])
if __name__=="__main__":
    d=int(sys.argv[1]); S=int(sys.argv[2]); ns=eval(sys.argv[3]); lim=float(sys.argv[4]); t0=time.time(); B=BS(d); sol={}
    print("d",d,"S",S,"eq",B.m,flush=True)
    for n in ns:
        lt=B.lt(n); ok=False; best=9e9
        for k in range(10**6):
            rng=np.random.default_rng(k+1000*n)
            near=[x for x in sol if (x-n)%2==0]
            if near and k<4:
                x=min(near,key=lambda q:abs(q-n)); bl=[(p,c,f) for (p,c,f) in sol[x]]; bl[0]=(n//2,)+bl[0][1:]
                if k: bl=[(p,c,[(mu,a+rng.normal(size=a.shape)*.02*k) for mu,a in f]) for p,c,f in bl]
            else: bl=[(p,np.ones(s),[(mu,rng.normal(size=(s,d))/np.sqrt(d)) for mu in mus]) for p,s,mus in shape(n,S)]
            f,bl,sv=solveb(B,bl,lt); best=min(best,f)
            if f<1e-10: ok=True;break
            if time.time()-t0>lim: break
        if ok: sol[n]=bl; print(" n",n,"OK",f"cond {sv[0]/sv[-1]:.0e} max {max(np.abs(a).max() for _,_,f in bl for _,a in f):.2f} try {k+1} {time.time()-t0:.0f}s",flush=True)
        else: print(" n",n,"no; best",f"{best:.1e}",k+1,flush=True)
        pickle.dump(sol,open(f"b{S}_{d}.pkl","wb"))
        if time.time()-t0>lim: break
