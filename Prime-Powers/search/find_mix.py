"""Search with mixed blocks: even n = two different 2-particle blocks, odd n = 2-particle blocks and one 3-particle block. Then certify exactly.
   python3 find_mix.py d "[n,...]" seconds out.json [seed]"""
import sys, os, time, json
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","Every-n")); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","Every-n","search"))
from fastblk import *
import verify as V, refine_blocks as RF
d=int(sys.argv[1]); ns=eval(sys.argv[2]); lim=float(sys.argv[3]); out=sys.argv[4]; sd=int(sys.argv[5]) if len(sys.argv)>5 else 0
B=FS(d); reps=V.representatives(d)
def shapes(n):
    L=[]
    if n%2:
        k=(n-3)//2
        for S,S3 in ((2,2),(3,2),(2,3),(3,3)): L.append(([(k,S,2)] if k else [])+[(1,S3,3)])
        if k>=2: L.append([(k-1,2,2),(1,2,2),(1,2,3)])
    else:
        k=n//2
        for a in {k//2,1}:
            for S in (2,3): L.append([(k-a,S,2),(a,S,2)] if k-a else [(a,S+1,2)])
    return L
for n in ns:
    done=json.load(open(out)) if os.path.exists(out) else []
    if any(r['n']==n and r['d']==d for r in done): continue
    lt=B.lt(n); t1=time.time(); sol=None; L=shapes(n); best=9
    for k in range(10**6):
        rng=np.random.default_rng(100000*sd+1000*n+k); sh=L[k%len(L)]; bl=[]
        for p,S,F in sh:
            sg=np.ones(S)
            if rng.random()<.6: sg[rng.integers(S)]=-1
            bl.append((p,sg,[(1,rng.normal(size=(S,d))/np.sqrt(d)) for _ in range(F)]))
        t3=time.time(); f,bl,sv=solveb(B,bl,lt,iters=160,st_max=15); best=min(best,f)
        print(f"   d={d} n={n} try {k+1} {sh} {f:.1e} {time.time()-t3:.0f}s",flush=True)
        if f<1e-10: sol=bl; break
        if time.time()-t1>lim: break
    if sol is None: print(f"d={d} n={n} NOT FOUND after {k+1} starts best {best:.1e} {time.time()-t1:.0f}s",flush=True); continue
    pickle.dump(sol,open(f"sol_{d}_{n}.pkl","wb"))
    print(f"d={d} n={n} search {time.time()-t1:.0f}s FOUND cond {sv[0]/sv[-1]:.0e}",flush=True)
