"""Homotopy in a real particle number from a certified record; Newton steps of minimum norm plus a pull towards balanced, bounded vectors.
   python3 cont2.py d n0 n1 source.json out.json [extra random restarts]"""
import sys, os, time, json, pickle
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","Every-n")); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","Every-n","search"))
from fastblk import *
import verify as V, refine_blocks as RF
from cont import ltr, load
def flat(bl): return np.concatenate([a.ravel() for _,_,f in bl for _,a in f])
def newton(B,bl,lt,it=12):
    for _ in range(it):
        o=B.FJ(bl,lt)
        if o is None: return 9e9,bl,None
        r,J=o; f=np.linalg.norm(r)
        if f<1e-11: return f,bl,J
        dx=-np.linalg.lstsq(J,r,rcond=1e-12)[0]; q=abs(dx).max()
        if not np.isfinite(q) or q>1: return 9e9,bl,None
        bl=step(bl,dx*min(1,.2/q),B.d)
    o=B.FJ(bl,lt); return (np.linalg.norm(o[0]) if o else 9e9),bl,(o[1] if o else None)
def relax(B,bl,lt,steps=15,eta=.3):
    """move along the solution set to lower the conditioning: descend the quartic norm, projected to ker J, then correct"""
    for _ in range(steps):
        o=B.FJ(bl,lt); J=o[1]; x=flat(bl); g=x**3*len(x)/(x@x); g-=J.T@np.linalg.lstsq(J.T,g,rcond=1e-12)[0]
        nb=step(bl,-eta*g*np.abs(x).max()/max(1e-9,abs(g).max())*.1,B.d); f,nb,_=newton(B,nb,lt)
        if f<1e-9: bl=nb
        else: eta/=2
        if eta<.02: break
    return bl
def run(d,n0,n1,src,out,B,reps):
    rec=[r for r in json.load(open(src)) if r['d']==d and r['n']==n0][0]; bl=load(rec); n=float(n0); h=.1; t0=time.time(); k=0
    prev=None
    while n<n1-1e-9:
        m=min(n+h,n1); x0=flat(bl)
        tr=[(bl[0][0]+(m-n)/2,)+bl[0][1:]]+bl[1:]
        if prev is not None: tr=step(tr,prev[0]*(m-n)/prev[1],d)
        f,nb,J=newton(B,tr,ltr(B,m))
        if f<1e-9:
            prev=(flat(nb)-x0,m-n) if len(flat(nb))==len(x0) else None; bl=nb; n=m; h=min(h*1.6,.4); k+=1
            if k%4==0: bl=relax(B,bl,ltr(B,n)); prev=None
            sv=np.linalg.svd(J,compute_uv=False); print(f"   d={d} n={n:.3f} cond {sv[0]/sv[-1]:.1e} {time.time()-t0:.0f}s",flush=True)
        else:
            h/=2; prev=None
            if h<2e-3: print(f"d={d} n={n1} FOLD near n={n:.3f} {time.time()-t0:.0f}s",flush=True); return
    bl=[(int(round(bl[0][0])),)+bl[0][1:]]+bl[1:]; bl=relax(B,bl,B.lt(n1),30); f,bl,J=newton(B,bl,B.lt(n1)); assert f<1e-9
    pickle.dump(bl,open(f"sol_{d}_{n1}.pkl","wb")); t2=time.time(); r=RF.refine(d,n1,bl,reps); ok=V.check(r,reps)
    print(f"d={d} n={n1} from {n0}: {t2-t0:.0f}s, certify {time.time()-t2:.0f}s {'PASS' if ok else 'FAIL'}",flush=True)
    if ok:
        done=json.load(open(out)) if os.path.exists(out) else []; done=[x for x in done if not(x['d']==d and x['n']==n1)]+[r]; json.dump(done,open(out,'w'))
if __name__=='__main__':
    d=int(sys.argv[1]); B=FS(d); reps=V.representatives(d); src,out=sys.argv[3:5]
    if not os.path.exists(out): json.dump([r for r in json.load(open(src)) if r['d']==d],open(out,'w'))
    for a,b in eval(sys.argv[2]):
        try: run(d,a,b,out,out,B,reps)
        except Exception as e: print('ERR',d,a,b,repr(e)[:200],flush=True)
