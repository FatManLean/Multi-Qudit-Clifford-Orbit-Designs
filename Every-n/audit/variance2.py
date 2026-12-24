"""Simulation of the random-vector step for d = p q and n = 2.  Builds the harmonic forms from the tests, normalises them through
exact operator traces, and compares sampled variances of the Taylor coefficients A_1 and A_2 with the bounds of the proof.
  python3 -B variance2.py 3 5 200 0     p q, samples for A_1, samples for A_2; needs NumPy and gcc"""
import os, sys, itertools, ctypes, subprocess, tempfile, numpy as np, time
from math import comb, factorial
from multiprocessing.pool import ThreadPool
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from verify import family
from bound2 import pm
PERM=list(itertools.permutations(range(3)))
p,q,N1,N2=map(int,sys.argv[1:5]); n=2; d=p*q; D=d**n; DA,DB=p**n,q**n
so=os.path.join(tempfile.mkdtemp(),'ev.so'); subprocess.check_call(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC',os.path.join(os.path.dirname(os.path.abspath(__file__)),'ev.c'),'-o',so]); lib=ctypes.CDLL(so); P=lambda x:x.ctypes.data_as(ctypes.c_void_p)
full=lambda T,m:frozenset(tuple((v+x)%m for v in w) for w in T for x in range(m))
Fp=[full(T,p) for T in family(p)]; Fq=[full(T,q) for T in family(q)]
act=lambda T,s,t:frozenset(tuple(w[i] for i in s)+tuple(w[3+i] for i in t) for w in T)
tr=lambda T:frozenset(w[3:]+w[:3] for w in T)
def cls(a,b): return min(((sorted(act(a,s,t)),sorted(act(b,s,t))) for s in PERM for t in PERM))
idp=frozenset((x+x) for x in itertools.product(range(p),repeat=3)); idq=frozenset((x+x) for x in itertools.product(range(q),repeat=3))
swp=act(idp,(0,1,2),(1,0,2))
# ordered generators: identity, swap_A, class S, everything
gens=[(idp,idq),(swp,idq)]+[(a,idq) for a in Fp]+[(a,b) for a in Fp for b in Fq]
seen={};order=[]
for k,(a,b) in enumerate(gens):
    c=repr(cls(a,b))
    if c not in seen: seen[c]=len(order); order.append((a,b,k))
nS=sum(o[2]<2+len(Fp) for o in order)
print("classes",len(order),"in H-span",nS,flush=True)
def ip(x,y):   # tr(Pi r_x Pi r_y^dagger)
    s=0
    for u in PERM:
        for v in PERM: s+=(len(x[0]&act(y[0],u,v))*len(x[1]&act(y[1],u,v)))**n
    return s/36
# hermitian generators as real combinations of (X, X^dagger): X+X^d, i(X-X^d)
K=len(order); G=np.array([[ip(a,b) for b in order] for a in order]); Gt=np.array([[ip(a,(tr(b[0]),tr(b[1]))) for b in order] for a in order])
# basis vectors: coefficient c (complex) meaning form f = Re(sum c_k t_k), operator (sum c X + h.c.)/2
def herm(c,e): return 0.5*np.real(c@G@e.conj()+c@Gt@e)
I=np.eye(K)
def extend(B,L):
    new=[]
    for c in L:
        c=c.astype(complex); n0=herm(c,c)
        for _ in range(3):
            for b in B+new: c=c-herm(c,b)*b
        if n0>1e-9 and herm(c,c)>1e-7*max(n0,1): new.append(c/np.sqrt(herm(c,c)))
    return new
low=extend([],[I[0],I[1]]); S=extend(low,[x*I[k] for k in range(nS) for x in (1,1j)]); O=extend(low+S,[x*I[k] for k in range(K) for x in (1,1j)])
print("lower",len(low),"S sextics",len(S),"O sextics",len(O),flush=True)
Cf=np.array(S+O)/np.sqrt(2304.); m=1+len(Cf); deg=np.array([4]+[6]*len(Cf)); isS=np.array([1]+[1]*len(S)+[0]*len(O),bool)
crt={ (x%p,x%q):x for x in range(d)}
tabs=[]
for a,b,_ in order:
    tabs.append(np.array([[crt[u[i],w[i]] for i in range(6)] for u in a for w in b],np.int32))
pool=ThreadPool(2)
def quartic(z):
    M=np.zeros((DA,DB),complex); 
    for x in range(d):
        for y in range(d): M[(x%p)*p+y%p,(x%q)*q+y%q]=z[x*d+y]
    r=M@M.conj().T; nn=np.vdot(z,z).real; a=(DA+DB)/(D+1); nm=np.sqrt(64*D*(D+1)/2*(1-a*a))
    f=(np.trace(r@r).real-a*nn*nn)/nm; g=4*(r@M); out=np.empty(D,complex)
    for x in range(d):
        for y in range(d): out[x*d+y]=g[(x%p)*p+y%p,(x%q)*q+y%q]
    return f,(out-4*a*nn*z)/nm
def allF(z):
    z=np.ascontiguousarray(z,complex)
    def one(k):
        t=np.zeros(1,complex);u=np.zeros(D,complex);v=np.zeros(D,complex); lib.ev(len(tabs[k]),P(tabs[k]),d,P(z),P(t),P(u),P(v)); return t[0],u,v
    R=pool.map(one,range(K)); t=np.array([r[0] for r in R]);U=np.array([r[1] for r in R]);V=np.array([r[2] for r in R])
    f4,g4=quartic(z)
    F=np.concatenate([[f4],(Cf@t).real]); grad=np.vstack([g4[None],Cf@U+(Cf@V).conj()])   # 2 d/dzbar Re(c t)
    return F,grad
dot=lambda a,b:np.real(a@b.conj().T)
rng=np.random.default_rng(7); t0=time.time()
z=rng.normal(size=D)+1j*rng.normal(size=D); F,g=allF(z); print("Euler check",np.abs(dot(g,z[None])[:,0]-deg*F).max()/np.abs(F).max(),f"{time.time()-t0:.1f}s per evaluation",flush=True)
FF=[];A1=[];A2=[]
for s in range(N1):
    z=rng.normal(size=D)+1j*rng.normal(size=D); F,g=allF(z); FF.append(F); V=g/deg[:,None]; A1.append(dot(g,V))
    if s<N2:
        T=np.zeros((m,m,m))
        for a in range(m):
            h=1e-3*np.linalg.norm(z)/np.linalg.norm(V[a]); T[:,a,:]=0.5*(dot(allF(z+h*V[a])[1],V)-dot(allF(z-h*V[a])[1],V))/(2*h)
        A2.append(T)
FF=np.array(FF);A1=np.array(A1)
C=FF.T@FF/N1; print("E F_iF_j - delta: max",round(np.abs(C-np.eye(m)).max(),3),"(noise ~",round(3/np.sqrt(N1),3),")"); print("E A_1 - I: max",round(np.abs(A1.mean(0)-np.eye(m)).max(),4))
RS=p**(2*n)-1; RO=min(q**(2*n)-1,2*D); RO=min(RO,(3**n-1)*q**n) if p==3 else RO
def bnd(k,X,Y):   # sum over index choices in the block, for index lists of degrees/classes
    v=0;mu=0
    for c in itertools.product(*[np.where(isS if x=='S' else ~isS)[0] for x in (X,)+Y]):
        l=deg[list(c)]
        if l[0]<k: continue
        u=(int(l[0])-k,)+tuple(int(x)-1 for x in l[1:]); ga=comb(int(l[0]),k)**2/np.prod([float(factorial(int(x))) for x in l])
        j=sum(isS[i] for i in c); Si=2*j-2 if j else 0; v+=ga*(pm(u+u)-pm(u)**2)*RS**(-Si/2)*RO**(-(2*k-Si)/2)
    return v
idx={'S':np.where(isS)[0],'O':np.where(~isS)[0]}
var1=((A1-np.eye(m))**2).mean(0)
for X in 'SO':
    for Y in 'SO':
        a=var1[np.ix_(idx[X],idx[Y])].sum(); b=bnd(1,X,(Y,)); print(f"A_1 block {X};{Y}: total variance {a:.4f}  bound {b:.4f}  {'ok' if a<=b else 'VIOLATED'}")
if N2:
    A2=np.array(A2); mean=A2.mean(0); v2=((A2-mean)**2).sum(0)/(N2-1)
    for X in 'SO':
        for Y in itertools.product('SO',repeat=2):
            a=v2[np.ix_(idx[X],idx[Y[0]],idx[Y[1]])].sum(); b=bnd(2,X,Y); print(f"A_2 block {X};{''.join(Y)}: total variance {a:.4f}  bound {b:.4f}  {'ok' if a<=b else 'VIOLATED'}")
print(f"{time.time()-t0:.0f}s")
