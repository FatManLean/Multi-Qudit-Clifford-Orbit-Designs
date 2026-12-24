import sys; from cont2 import *
d,n,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; B=FS(d); reps=V.representatives(d); bl=pickle.load(open(f"sol_{d}_{n}.pkl","rb")); lt=B.lt(n)
print([(p,len(c),len(f)) for p,c,f in bl]); f,bl,J=newton(B,bl,lt); print('res',f,'cond',(lambda s:s[0]/s[-1])(np.linalg.svd(J,compute_uv=False)),flush=True)
for z in range(3):
    b2=relax(B,bl,lt,10); f,b2,J=newton(B,b2,lt); s=np.linalg.svd(J,compute_uv=False); print('relaxed cond',s[0]/s[-1],flush=True); bl=b2
r=RF.refine(d,n,bl,reps); ok=V.check(r,reps)
if ok: done=json.load(open(out)) if os.path.exists(out) else []; done=[x for x in done if not(x['d']==d and x['n']==n)]+[r]; json.dump(done,open(out,'w'))
