"""Schmidt block of Section 6 at the real sizes: complex Wishart by Bartlett, 40-digit arithmetic, against the exact values
used by two_q.py.  python3 -B wishart2.py 7 11 1500     n q samples; needs NumPy and mpmath"""
import os, sys, numpy as np
from math import factorial
from mpmath import mp, mpf
mp.dps=40
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import two_q as T
n,q,S=map(int,sys.argv[1:4]); N=2**n; M=q**n; D=N*M
a=mpf(N+M)/(D+1); b=mpf(3*(N+M))/(D+4); c=(3-2*b*(N+M))/(3*(D+2))
rng=np.random.default_rng(3); KM=3
def pol_mul(A,B):
    R={}
    for (i,j),x in A.items():
        for (k,l),y in B.items():
            if i+j+k+l<=KM: R[i+k,j+l]=R.get((i+k,j+l),0)+x*y
    return R
eigs=[]
for s in range(S):
    # real standard Gaussian coordinates: E|G_ij|^2=2, diag^2 ~ chi^2_{2(M-i)}
    x=np.empty(N)
    for i in range(N):
        k=2.0*(M-i); g=rng.standard_gamma(k/2) if k<1e6 else None
        dev=(2*g-2*M)/(2*M) if g is not None else (rng.normal()*np.sqrt(2*k)+(-2*i))/(2*M)   # normal approx to chi^2 for k>=1e6
        x[i]=dev
    G=(rng.normal(size=(N,N))+1j*rng.normal(size=(N,N)))/np.sqrt(2.0*M); L=np.tril(G,-1)     # relative to sqrt(2M)
    di=np.sqrt(1+x); W=L@L.conj().T+L*di[None,:]+(L*di[None,:]).conj().T+np.diag(x)
    eigs.append(np.linalg.eigvalsh(W))
def vals(e):
    lam=np.array([2*mpf(M)*(1+mpf(float(t))) for t in e],object); p=[None]+[sum(lam**k) for k in range(1,6)]
    return lam,p[1],p[2],p[3]
raw=[]
for e in eigs:
    lam,p1,p2,p3=vals(e); raw.append((lam,p1,p2,p3,p2-a*p1**2,p3-b*p1*p2-c*p1**3))
n4=(sum(r[4]**2 for r in raw)/S)**mpf('0.5'); n6=(sum(r[5]**2 for r in raw)/S)**mpf('0.5')
# exact normalisation of h4 from the audit formula
n4x=mp.sqrt(64*mpf(D)*(D+1)/2*(1-a*a)); print("h4 norm: sample/exact",float(n4/n4x))
co={}
for lam,p1,p2,p3,h4,h6 in raw:
    # V_f = grad f/l = psi(rho) G ; grad p_k = 2k rho^{k-1} G
    psi4=(4*lam-a*2*p1*2)/4/n4x; psi6=(6*lam**2-b*(p2*2+p1*4*lam)-c*3*p1**2*2)/6/n6
    Z={(0,0):1+0*lam,(1,0):psi4,(0,1):psi6}; Z2=pol_mul(Z,Z); R=[None]; cur={(0,0):1+0*lam}
    for k in range(1,4):
        cur=pol_mul(cur,{i:v*lam for i,v in Z2.items()}); R.append({i:sum(v) for i,v in cur.items()})
    P1,P2,P3=R[1:]; P11=pol_mul(P1,P1)
    F4=dict(P2); 
    for i,v in P11.items(): F4[i]=F4.get(i,0)-a*v
    F6=dict(P3)
    for i,v in pol_mul(P1,P2).items(): F6[i]=F6.get(i,0)-b*v
    for i,v in pol_mul(P11,P1).items(): F6[i]=F6.get(i,0)-c*v
    for nm,F,nr in ((4,F4,n4x),(6,F6,n6)):
        for (i,j),v in F.items(): co.setdefault((nm,i,j),[]).append(float(v/nr))
U=T.schmidt_exact(n,x=M)
for k in range(1,KM+1):
    V=sum(np.var(v,ddof=1)*factorial(i)*factorial(j)/factorial(k) for (nm,i,j),v in co.items() if i+j==k)
    Mm=sum(np.mean(v)**2*factorial(i)*factorial(j)/factorial(k) for (nm,i,j),v in co.items() if i+j==k)
    print(f"n={n} q={q} order {k}: variance sampled {V:.4g} exact {float(U[k][0]):.4g}   mean^2 sampled {Mm:.4g} exact {float(U[k][1]) if k>1 else 2.0:.4g}")
