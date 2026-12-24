import numpy as np, pickle, verify45 as V
from scipy.optimize import least_squares
from tt import tval
p,t,n=5,5,1; cl,_=V.classes(t,p); X=[np.array(V.points(T,p)) for T,_ in cl]; ta=np.array([float(V.tau(f,t,p,n)) for _,f in cl]); rng=np.random.default_rng(3)
def F(v): z=v[:p]+1j*v[p:]; z=z/np.linalg.norm(z); return np.array([tval(z,x,t,1).real for x in X])/ta-1
for k in range(20):
    r=least_squares(F,rng.normal(size=10),xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=300)
    print(k,r.cost,flush=True)
    if r.cost<1e-26: z=r.x[:p]+1j*r.x[p:]; pickle.dump([z/np.linalg.norm(z)],open('sol_5_5_1_complex.pkl','wb')); break
