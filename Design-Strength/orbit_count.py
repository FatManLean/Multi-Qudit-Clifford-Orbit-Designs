"""Numerical test of the orbit counts (Section 8 of Design-Strength.pdf): least number of one-particle Clifford orbits forming a t-design.  NumPy, SciPy.
   python3 -B orbit_count.py      (about ten minutes)"""
import numpy as np, itertools, sys
from math import comb, gcd
from scipy.optimize import least_squares
def group(d):
    """Clifford group of Z_d (one particle) modulo phases, by closure on generators; returned as matrices with canonical phase"""
    w=np.exp(2j*np.pi/d); r=np.arange(d); F=w**np.outer(r,r)/np.sqrt(d)
    S=np.diag(np.exp(1j*np.pi*r*r/d) if d%2==0 else w**(r*(r+1)//2%d))      # symplectic up to a Weyl operator
    def key(M):
        i=np.argmax(abs(M.ravel())>1e-6); M=M*np.exp(-1j*np.angle(M.ravel()[i])); return M,tuple(np.round(M.ravel(),5).view(float)+0.0)
    I,k=key(np.eye(d,dtype=complex)); seen={k:I}; todo=[I]; X=np.roll(np.eye(d),1,0); Z=np.diag(w**r)
    # symplectic cosets: keep one per action on labels
    def act(M):
        out=[]
        for P in (X,Z):
            Q=M@P@M.conj().T
            for a in range(d):
                c=np.array([Q[(x+a)%d,x] for x in r])
                if abs(c[0])>.5: b=int(np.round(np.angle(c[1]/c[0])*d/2/np.pi))%d; out+=[a,b]; break
        return tuple(out)
    seen={act(I):I}; todo=[I]
    while todo:
        M=todo.pop()
        for g in (F,S):
            N=g@M; a=act(N)
            if a not in seen: seen[a]=N; todo.append(N)
    G=np.array(list(seen.values())); W=np.array([np.linalg.matrix_power(X,i)@np.linalg.matrix_power(Z,j) for i in range(d) for j in range(d)])
    return G,W
def sl2(d): return sum(1 for a,b,c,e in itertools.product(range(d),repeat=4) if (a*e-b*c)%d==1%d)
def orbit(z,G,W): return np.einsum('wab,gb->wga',W,G@z).reshape(-1,len(z))
def test(d,t,k,starts,equal,rng,J):
    G,W=GR[d]; ph=rng.normal(size=(J,d))+1j*rng.normal(size=(J,d)); ph/=np.linalg.norm(ph,axis=1)[:,None]; O=np.array([orbit(x,G,W) for x in ph]).conj(); c=comb(d+t-1,t)
    def split(v):
        zs=[v[2*d*i:2*d*i+d]+1j*v[2*d*i+d:2*d*(i+1)] for i in range(k)]; zs=[z/np.linalg.norm(z) for z in zs]
        w=np.ones(k)/k if equal else v[2*d*k:]**2/np.sum(v[2*d*k:]**2); return zs,w
    def f(v):
        zs,w=split(v); return sum(wi*np.mean(abs(O@z)**(2*t),1) for wi,z in zip(w,zs))*c-1
    best=None
    for s in range(starts):
        r=least_squares(f,np.concatenate([rng.normal(size=2*d*k),np.ones(0 if equal else k)]),xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=300)
        if best is None or r.cost<best.cost: best=r
        if r.cost<1e-25: break
    zs,w=split(best.x); Os=[orbit(z,G,W) for z in zs]
    fp=sum(w[i]*w[j]*np.mean(abs(Os[i].conj()@zs[j])**(2*t)) for i in range(k) for j in range(k))*c-1
    return s+1,best.cost,fp
GR={}
rng=np.random.default_rng(5)
if __name__=='__main__':
    """least number of one-qudit Clifford orbits (equal weights) whose union is a t-design, by numerical minimization of frame potentials"""
    for d in (3,4,6):
        GR[d]=group(d); assert len(GR[d][0])==sl2(d),(d,len(GR[d][0]),sl2(d))
    for d,t,k,st in ((4,4,1,12),(4,4,2,20),(6,4,1,8),(6,4,2,8),(3,6,1,12),(3,6,2,12),(3,7,2,12),(3,7,3,12)):
        J={3:20,4:24,6:40}[d]
        s,c,fp=test(d,t,k,st,True,rng,J); print(f"d={d} n=1 t={t} orbits={k} starts={s} least squares cost={c:.1e} frame potential/Haar - 1 = {fp:.1e} {'DESIGN' if abs(fp)<1e-10 else 'no'}",flush=True)
