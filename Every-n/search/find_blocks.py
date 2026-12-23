from fastblk import *
import time
d=int(sys.argv[1]); ns=eval(sys.argv[2]); SS=eval(sys.argv[3]); tag=sys.argv[4]; B=FS(d); fn=f"d_{d}_{tag}.pkl"; sol={}; t0=time.time()
for n in ns:
    lt=B.lt(n); best=9; near=[x for x in sol if (x-n)%2==0]
    for k in range(10**6):
        rng=np.random.default_rng(k); S=SS[k%len(SS)]
        if near and k==0: x=min(near,key=lambda q:abs(q-n)); bl=[(p,c,f) for (p,c,f) in sol[x]]; bl[0]=(n//2,)+bl[0][1:]
        else: bl=[(p,np.ones(s),[(mu,rng.normal(size=(s,d))/np.sqrt(d)) for mu in mus]) for p,s,mus in shape(n,S)]
        f,bl,sv=solveb(B,bl,lt,iters=500,st_max=60); best=min(best,f)
        if f<1e-10: sol[n]=bl; pickle.dump(sol,open(fn,"wb")); print(" n",n,"OK S",len(bl[0][1]),f"cond {sv[0]/sv[-1]:.0e} try {k+1} {time.time()-t0:.0f}s",flush=True); break
        print("   ",n,S,f"{f:.1e} {time.time()-t0:.0f}s",flush=True)
print("done",flush=True)
