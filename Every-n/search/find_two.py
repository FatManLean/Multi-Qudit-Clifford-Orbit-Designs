"""n = 2: search a two-term block from random starts, then certify exactly.
   python3 find_two.py "[16,18,20]" 900 two.json      (dimensions, seconds per dimension, output file)"""
import sys, os, time, json, pickle
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from fastblk import *
import verify as V, refine_blocks as RF
out=sys.argv[3] if len(sys.argv)>3 else 'two.json'
done=json.load(open(out)) if os.path.exists(out) else []
have={r['d'] for r in done}
for d in eval(sys.argv[1]):
    if d in have: continue
    t0=time.time(); B=FS(d); lt=B.lt(2); t1=time.time(); sol=None
    for k in range(400):
        rng=np.random.default_rng(k); S=3 if k%3==2 else 2
        bl=[(1,np.ones(S),[(1,rng.normal(size=(S,d))/np.sqrt(d)),(1,rng.normal(size=(S,d))/np.sqrt(d))])]
        f,bl,sv=solveb(B,bl,lt,iters=300,st_max=40)
        if f<1e-10: sol=bl; break
        if time.time()-t1>float(sys.argv[2]): break
    if sol is None: print(f"d={d} tests={B.m} NOT FOUND after {k+1} starts {time.time()-t0:.0f}s",flush=True); continue
    t2=time.time(); reps=V.representatives(d); r=RF.refine(d,2,sol,reps); ok=V.check(r,reps)
    print(f"d={d} tests={B.m} search {t2-t1:.0f}s (start {k+1}, S={len(sol[0][1])}) certify {time.time()-t2:.0f}s {'PASS' if ok else 'FAIL'}",flush=True)
    if ok: done.append(r); json.dump(done,open(out,'w'))
