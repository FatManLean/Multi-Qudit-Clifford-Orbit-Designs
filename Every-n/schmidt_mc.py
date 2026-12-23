"""Monte Carlo check of schmidt_exact.py.  Eigenvalues are sampled in floating point; power sums and the Taylor
coefficients are then evaluated exactly (Fractions), avoiding cancellation."""
import numpy as np, sys
from fractions import Fraction as Q
from math import factorial
import schmidt_exact as X
n,q,N=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); DA,DB=2**n,q**n
S=X.Setup(DA,DB); c2={4:1/Q(S.n4),6:1/Q(S.n6)}
ex={a:S.expand(a,2) for a in (4,6)}
rng=np.random.default_rng(0); vals={}
for t in range(N):
    G=rng.normal(size=(DA,DB))+1j*rng.normal(size=(DA,DB))
    lam=[Q(float(x)) for x in np.linalg.eigvalsh(G@G.conj().T)]
    pk={k:sum(x**k for x in lam) for k in range(1,8)}
    for a in (4,6):
        for key,A in ex[a].items():
            k=sum(key)
            if k in (1,2):
                v=sum(c*Q(1).__class__(1)*np.prod([pk[j] for j in mu]) if mu else c for mu,c in A.items())
                w=float(c2[a]*c2[4]**key[0]*c2[6]**key[1]); vals.setdefault((a,key),[]).append(float(v)*w**.5)
for k in (1,2):
    var=0; m2=0
    for (a,key),v in vals.items():
        if sum(key)!=k: continue
        wt=factorial(key[0])*factorial(key[1])/factorial(k); v=np.array(v); var+=v.var()*wt; m2+=(v.mean()-(1 if k==1 and ((a==4 and key==(1,0)) or (a==6 and key==(0,1))) else 0))**2*wt
    print(f"k={k} Monte Carlo: sqrt var {var**.5:.3e} |mean| {m2**.5:.3e}")
