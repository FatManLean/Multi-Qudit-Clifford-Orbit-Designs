"""Homotopy in the particle number: treat n (and the power of the first block) as real, track the solution from a certified record at n0 to n1 = n0+2k, then certify exactly.
   python3 cont.py d n0 n1 source.json out.json"""
import sys, os, time, json, pickle
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","Every-n")); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","Every-n","search"))
from fastblk import *
import verify as V, refine_blocks as RF
def ltr(B,n):
    D=float(B.d)**n; return np.array([np.log(sum(float(x)**n for x in f))-np.log(D)-np.log(D+1)-np.log(D+2) for f in B.F])
def load(rec):
    S=2.0**rec['bits']; return [(b['power'],np.array(b['signs'],float),[(1,np.array([[int(x)/S for x in v] for v in a])) for a in b['factors']]) for b in rec['blocks']]
def run(d,n0,n1,src,out,B=None,reps=None):
    B=B or FS(d); reps=reps or V.representatives(d)
    rec=[r for r in json.load(open(src)) if r['d']==d and r['n']==n0][0]; bl=load(rec)
    # first block carries the power that grows
    n=float(n0); h=0.25; t0=time.time(); ok=True
    while n<n1-1e-9:
        m=min(n+h,n1); trial=[(bl[0][0]+(m-n)/2,)+bl[0][1:]]+bl[1:]
        f,nb,sv=solveb(B,trial,ltr(B,m),iters=60,st_max=10)
        if f<1e-9: bl=nb; n=m; h=min(h*1.5,1.0); print(f"   d={d} n={n:.3f} cond {sv[0]/sv[-1]:.1e} {time.time()-t0:.0f}s",flush=True)
        else:
            h/=2; print(f"   d={d} step to {m:.3f} failed ({f:.1e}), h={h:.4f}",flush=True)
            if h<1e-3: ok=False; break
    if not ok: print(f"d={d} n={n1} FOLD near n={n:.3f}",flush=True); return None
    bl=[(int(round(bl[0][0])),)+bl[0][1:]]+bl[1:]; f,bl,sv=solveb(B,bl,B.lt(n1),iters=60)
    assert f<1e-10; t2=time.time(); r=RF.refine(d,n1,bl,reps); okc=V.check(r,reps)
    print(f"d={d} n={n1} continued from {n0} in {t2-t0:.0f}s, certify {time.time()-t2:.0f}s {'PASS' if okc else 'FAIL'}",flush=True)
    if okc:
        done=json.load(open(out)) if os.path.exists(out) else []; done=[x for x in done if not (x['d']==d and x['n']==n1)]+[r]; json.dump(done,open(out,'w'))
    return r if okc else None
if __name__=='__main__':
    d,n0,n1=map(int,sys.argv[1:4]); run(d,n0,n1,sys.argv[4],sys.argv[5])
