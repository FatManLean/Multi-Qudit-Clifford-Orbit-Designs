"""Homotopy in the power of the LAST block: start = blocks of a certified record at n0 plus a one-particle factor chi of power s (s from 0 to s1).
   python3 cont3.py d n0 chi_source_n s1 source.json out.json"""
import sys
from cont2 import *
def main(d,n0,nchi,s1,src,out):
    B=FS(d); reps=V.representatives(d); recs=json.load(open(src))
    bl=load([r for r in recs if r['d']==d and r['n']==n0][0]); chi=[b for b in load([r for r in recs if r['d']==d and r['n']==nchi][0]) if len(b[2])==1 and len(b[1])==1][0]
    s=0.0; h=.05; t0=time.time(); prev=None; k=0
    while s<s1-1e-9:
        m=min(s+h,s1); tr=bl[:-1]+[(m,)+bl[-1][1:]] if s>0 else bl+[(m,)+chi[1:]]
        if prev is not None: tr=step(tr,prev[0]*(m-s)/prev[1],d)
        f,nb,J=newton(B,tr,ltr(B,n0+m))
        if f<1e-9:
            if s>0: prev=(flat(nb)-flat(bl),m-s)
            bl=nb; s=m; h=min(h*1.5,.25); k+=1
            if k%5==0: bl=relax(B,bl,ltr(B,n0+s),8); prev=None
            sv=np.linalg.svd(J,compute_uv=False); print(f"   d={d} n={n0+s:.3f} cond {sv[0]/sv[-1]:.1e} {time.time()-t0:.0f}s",flush=True)
        else:
            h/=2; prev=None
            if h<1e-3: print(f"d={d} n={n0+s1} FOLD near {n0+s:.3f}",flush=True); return
    n=n0+int(round(s1)); bl=bl[:-1]+[(int(round(s1)),)+bl[-1][1:]]; bl=relax(B,bl,B.lt(n),20); f,bl,J=newton(B,bl,B.lt(n)); assert f<1e-9
    pickle.dump(bl,open(f"sol_{d}_{n}.pkl","wb")); t2=time.time(); r=RF.refine(d,n,bl,reps); ok=V.check(r,reps)
    print(f"d={d} n={n} certify {time.time()-t2:.0f}s {'PASS' if ok else 'FAIL'}",flush=True)
    if ok: done=json.load(open(out)) if os.path.exists(out) else []; done=[x for x in done if not(x['d']==d and x['n']==n)]+[r]; json.dump(done,open(out,'w'))
main(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5],sys.argv[6])
