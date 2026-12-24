"""Single-orbit projective t-designs for the n-qudit Clifford group, p odd prime (Gross-Nezami-Walter tests).
Tests: stochastic Lagrangian T in F_p^{2t}; R(T) = sum_{(x,y) in T} |x><y| on t copies; t_T(Psi) = <Psi^{(x)t}| R(T)^{(x)n} |Psi^{(x)t}>.
Orbit is an exact t-design iff t_T(Psi) = tau_T |Psi|^{2t} for every T, tau_T = sum_pi f_pi(T)^n / prod_{i<t}(D+i), f_pi(T) = #{(x,y) in T: x = pi y}."""
import itertools, numpy as np
from lagr import lagrangians, rref
def pts(T,p):
    T=np.array(T); c=np.array(list(itertools.product(range(p),repeat=len(T)))); return c@T%p
def classes(p,t,real=True):
    S=list(lagrangians(t,p)); idx={T:i for i,T in enumerate(S)}; par=list(range(len(S)))
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    gens=[]
    for off in (0,t):
        a=list(range(2*t)); a[off],a[off+1]=a[off+1],a[off]; gens.append(a)
        a=list(range(2*t)); a[off:off+t]=a[off+1:off+t]+[a[off]]; gens.append(a)
    if real: gens.append(list(range(t,2*t))+list(range(t)))
    for i,T in enumerate(S):
        for g in gens:
            U=rref([[r[g[j]] for j in range(2*t)] for r in T],p); x,y=fd(i),fd(idx[U])
            if x!=y: par[x]=y
    cl={}
    for i,T in enumerate(S): cl.setdefault(fd(i),[]).append(T)
    PI=list(itertools.permutations(range(t))); out=[]
    for members in cl.values():
        X=pts(members[0],p); f=[int(np.all(X[:,:t]==X[:,[t+q for q in pi]],1).sum()) for pi in PI]
        out.append(dict(T=members[0],X=X,f=f,size=len(members),trivial=max(f)==p**t))
    return out
def tau(c,n,p,t):
    from fractions import Fraction as Q
    D=p**n; den=1
    for i in range(t): den*=D+i
    return Q(sum(x**n for x in c['f']),den)
def tval(psi,X,t,n):
    """numerical t_T for psi of shape (p,)*n, n=1 or 2 (complex allowed)"""
    if n==1: return (np.prod(psi[X[:,:t]],1)@np.prod(psi.conj()[X[:,t:]],1))
    tot=np.ones((len(X),len(X)),complex)
    for i in range(t): tot=tot*psi[np.ix_(X[:,i],X[:,i])]
    for i in range(t,2*t): tot=tot*psi.conj()[np.ix_(X[:,i],X[:,i])]
    return tot.sum()
