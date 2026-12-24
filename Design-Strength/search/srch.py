import sys, numpy as np, pickle, time
from tt import *
from scipy.optimize import least_squares
p,t,n=map(int,sys.argv[1:4]); real=sys.argv[4]=='real'; tries=int(sys.argv[5])
C=classes(p,t,real); NT=[c for c in C if not c['trivial']]; ta=np.array([float(tau(c,n,p,t)) for c in NT])
print(f"p={p} t={t} n={n} classes={len(C)} nontrivial={len(NT)}",flush=True)
sh=(p,)*n; dim=p**n
def unpack(v): z=(v[:dim] if real else v[:dim]+1j*v[dim:]).reshape(sh); return z/np.linalg.norm(z)
def F(v): z=unpack(v); return np.array([tval(z,c['X'],t,n).real for c in NT])/ta-1
rng=np.random.default_rng(int(sys.argv[6]) if len(sys.argv)>6 else 0); sols=[]
for k in range(tries):
    r=least_squares(F,rng.normal(size=dim*(1 if real else 2)),xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=400)
    if r.cost<1e-26:
        z=unpack(r.x); sv=np.linalg.svd(r.jac,compute_uv=False); sols.append(z)
        print(f"  try {k+1}: solution, residual {np.abs(F(r.x)).max():.1e}, jacobian sv min/max {sv[-1]/sv[0]:.1e}",flush=True)
        if len(sols)>=3: break
pickle.dump(sols,open(f"sol_{p}_{t}_{n}_{sys.argv[4]}.pkl","wb"))
