"""Turn float solutions into high-precision integer records (uses the verifier's own evaluation)."""
import sys,json,pickle,numpy as np,scipy.linalg as sl
from math import log2
from verify import *
def relations(d,reps):
    rng=np.random.default_rng(3); k=len(reps); X=[]
    ix=[np.array([[(v+x)%d for v in w] for w in T for x in range(d)]) for T,_ in reps]
    for _ in range(3*k+6):
        p=rng.normal(size=d); p/=np.linalg.norm(p); X.append([1.]+[np.prod(p[i],1).sum() for i in ix])
    X=np.array(X); keep=[]; cur=X[:,[0]]
    for i in range(k):
        t=np.c_[cur,X[:,i+1]]; s=np.linalg.svd(t/np.linalg.norm(t,axis=0),compute_uv=False)
        if s[-1]>1e-7: cur=t; keep.append(i)
    rel={}
    for i in range(k):
        if i in keep: continue
        q=np.linalg.lstsq(cur,X[:,i+1],rcond=None)[0]; rel[str(i)]=[str(Q(float(x)).limit_denominator(5000)) for x in q]
    return keep,rel
def refine(d,n,sg,P,reps):
    R=len(P); c=[int(x) for x in sg]
    def FJ(Pi,bits):
        S=1<<bits; ip=[[sum(x*y for x,y in zip(p,q)) for q in Pi] for p in Pi]
        N=sum(c[r]*c[s]*ip[r][s]**n for r in range(R) for s in range(R))
        dN=[[2*n*c[r]*sum(c[s]*ip[r][s]**(n-1)*Pi[s][a] for s in range(R)) for a in range(d)] for r in range(R)]
        F=[];J=[]
        for T,f in reps:
            t,g=evaluate(d,n,T,c,Pi); w=1/tau(d,n,f)
            F.append((w*t-N**3)/S**(6*n)); J.append([float((w*g[a//d][a%d]-3*N*N*dN[a//d][a%d])/S**(6*n-1)) for a in range(R*d)])
        return F,np.array(J)
    m=len(reps); umax=np.abs(P).max(); 
    lg=max(0,3*n*log2(d*umax*umax))+n*log2(d)+2*log2(6*n)+6*log2(R)+18   # log2 of the variation constant
    rb=int(lg)+8; bits=rb+40
    Pi=[[int(round(float(x)*2**52))<<(bits-52) if bits>=52 else int(round(float(x)*2**bits)) for x in p] for p in P]
    F,J=FJ(Pi,bits); _,_,piv=sl.qr(J,pivoting=True); act=sorted(int(x) for x in piv[:m]); Cinv=np.linalg.inv(J[:,act])
    CB=40; Ci=[[int(round(x*2**CB)) for x in row] for row in Cinv]
    for it in range(60):
        st=[sum(Q(Ci[i][k],1<<CB)*F[k] for k in range(m)) for i in range(m)]
        if max(abs(s) for s in st)<Q(1,1<<(rb+20)): break
        for i,a in enumerate(act): Pi[a//d][a%d]-=round(st[i]*(1<<bits))
        F,J=FJ(Pi,bits)
    Cinv=np.linalg.inv(J[:,act]); Ci=[[int(round(x*2**CB)) for x in row] for row in Cinv]
    return dict(d=d,n=n,signs=c,bits=bits,rho_bits=rb,C_bits=CB,active=act,P=[[str(x) for x in p] for p in Pi],C=[[str(x) for x in r] for r in Ci])
