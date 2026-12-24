"""even n for d: take the two-particle block of an odd-n record, re-solve at n-1 by Levenberg-Marquardt, then continue upwards"""
import sys; from cont2 import *
import cont2
def main(d,src,nodd,targets,out,extra=0,seed=0):
    B=FS(d); reps=V.representatives(d); rec=[r for r in json.load(open(src)) if r['d']==d and r['n']==nodd][0]; bl=load(rec)[:1]; n=nodd-1
    rng=np.random.default_rng(seed); t0=time.time()
    for a in range(20):
        b2=step(bl,(0 if a==0 else .03*a)*rng.normal(size=len(flat(bl))),d); b2=[(n/2,)+b2[0][1:]]
        f,b2,sv=solveb(B,b2,ltr(B,n),iters=200,st_max=25); print(f"   start n={n} attempt {a} res {f:.1e} {time.time()-t0:.0f}s",flush=True)
        if f<1e-9: break
    b2=relax(B,b2,ltr(B,n),30); n0=n; bl=b2; h=.1; prev=None; n=float(n); k=0
    for tgt in targets:
        while n<tgt-1e-9:
            m=min(n+h,tgt); x0=flat(bl); tr=[(m/2,)+bl[0][1:]]
            if prev is not None: tr=step(tr,prev[0]*(m-n)/prev[1],d)
            f,nb,J=newton(B,tr,ltr(B,m))
            if f<1e-9:
                prev=(flat(nb)-x0,m-n); bl=nb; n=m; h=min(h*1.5,.4); k+=1
                if k%5==0: bl=relax(B,bl,ltr(B,n),8); prev=None
                sv=np.linalg.svd(J,compute_uv=False); print(f"   d={d} n={n:.3f} cond {sv[0]/sv[-1]:.1e} {time.time()-t0:.0f}s",flush=True)
            else:
                h/=2; prev=None
                if h<1e-3: print(f"d={d} n={tgt} FOLD near {n:.3f}",flush=True); return
        b=[(tgt//2,)+bl[0][1:]]; b=relax(B,b,B.lt(tgt),20); f,b,J=newton(B,b,B.lt(tgt)); t2=time.time(); pickle.dump(b,open(f"sol_{d}_{tgt}.pkl","wb"))
        r=RF.refine(d,tgt,b,reps); ok=V.check(r,reps); print(f"d={d} n={tgt} certify {time.time()-t2:.0f}s {'PASS' if ok else 'FAIL'}",flush=True)
        if ok: done=json.load(open(out)) if os.path.exists(out) else []; done=[x for x in done if not(x['d']==d and x['n']==tgt)]+[r]; json.dump(done,open(out,'w'))
main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),eval(sys.argv[4]),sys.argv[5],seed=int(sys.argv[6]) if len(sys.argv)>6 else 0)
