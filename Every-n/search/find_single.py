from refine_single import *; import time
def polyJ(ix,p,d):
    M=p[ix]; L=np.ones_like(M); R=np.ones_like(M)
    for k in range(1,6): L[:,k]=L[:,k-1]*M[:,k-1]; R[:,5-k]=R[:,6-k]*M[:,6-k]
    G=L*R; return (M[:,0]*G[:,0]).sum(), np.bincount(ix.ravel(),G.ravel(),d)
out=[]
for d in eval(sys.argv[1]):
    t0=time.time(); reps=representatives(d); keep,rel=relations(d,reps); kr=[reps[i] for i in keep]
    ix=[np.array([[(v+x)%d for v in w] for w in T for x in range(d)]) for T,_ in kr]; ta=np.array([float(tau(d,1,f)) for _,f in kr])
    best=None
    for sd in range(20):
        rng=np.random.default_rng(sd); p=rng.normal(size=d); p/=np.linalg.norm(p); lam=1e-2
        def FJ(p):
            o=[polyJ(i,p,d) for i in ix]; nn=p@p
            return np.array([a/t-nn**3 for (a,_),t in zip(o,ta)]+[nn-1]),np.array([g/t-6*nn*nn*p for (_,g),t in zip(o,ta)]+[2*p])
        r,J=FJ(p); f=np.linalg.norm(r)
        for it in range(200):
            A=J@J.T; dx=-J.T@np.linalg.solve(A+lam*np.trace(A)/len(A)*np.eye(len(A)),r); q=np.abs(dx).max(); dx*=min(1,.2/q)
            rn,Jn=FJ(p+dx); fn=np.linalg.norm(rn)
            if fn<f: p=p+dx;r,J,f=rn,Jn,fn;lam=max(lam/6,1e-15)
            else: lam*=5
            if f<1e-12 or lam>1e8: break
        if f<1e-9:
            sv=np.linalg.svd(J,compute_uv=False)
            if best is None or sv[0]/sv[-1]<best[0]: best=(sv[0]/sv[-1],p)
            if best[0]<300: break
    rec=refine(d,1,[1],best[1][None,:],kr); rec['keep']=keep; rec['relations']=rel; out.append(rec)
    ok=check(rec,reps); print(d,'classes',len(reps),'kept',len(keep),f"cond {best[0]:.0e} {time.time()-t0:.0f}s",flush=True)
    json.dump(out,open(sys.argv[2],'w'))
