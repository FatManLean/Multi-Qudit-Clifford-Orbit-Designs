"""Search with signed two-particle blocks, then certify exactly (Section 4).
   python3 find_signed.py 22 "[5,6]" 3000 out.json      (d, particle numbers, seconds per n, output file)"""
import sys, os, time, json
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from fastblk import *
import verify as V, refine_blocks as RF
d=int(sys.argv[1]); ns=eval(sys.argv[2]); lim=float(sys.argv[3]); out=sys.argv[4]
done=json.load(open(out)) if os.path.exists(out) else []; have={r['n'] for r in done if r['d']==d}
B=FS(d); reps=V.representatives(d)
for n in ns:
    if n in have: continue
    lt=B.lt(n); t1=time.time(); sol=None
    for k in range(10**6):
        rng=np.random.default_rng(7000*n+k); S=[2,3,3,4][k%4]; sg=[np.array([1.,-1.]),np.array([1.,1.,-1.]),np.array([1.,-1.,-1.]),np.array([1.,1.,-1.,-1.])][k%4]
        bl=[(p,(sg if p>1 else np.ones(s)),[(mu,rng.normal(size=(s,d))/np.sqrt(d)) for mu in mus]) for p,s,mus in shape(n,S)]
        f,bl,sv=solveb(B,bl,lt,iters=300,st_max=40)
        if f<1e-10: sol=bl; break
        if time.time()-t1>lim: break
    if sol is None: print(f"d={d} n={n} NOT FOUND after {k+1} starts {time.time()-t1:.0f}s",flush=True); continue
    t2=time.time(); r=RF.refine(d,n,sol,reps); ok=V.check(r,reps)
    print(f"d={d} n={n} search {t2-t1:.0f}s (start {k+1}, S={len(sol[0][1])}) certify {time.time()-t2:.0f}s {'PASS' if ok else 'FAIL'}",flush=True)
    if ok:
        done.append(r); json.dump(done,open(out,'w'))
