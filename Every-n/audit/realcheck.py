"""Check of the lemma on sector shares (Section 8): for n = 1 build the real symmetric tensor of invariant harmonic sextics,
flatten two slots, and compare the top eigenvalues of K K^T with 0.6 f_s / N_s computed from the operator.
  python3 -B realcheck.py 4 4      d and the prime used for class S (needs NumPy; d = 8 takes a few minutes)"""
import numpy as np, itertools, sys
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from verify import family
from refined_sectors import full, act, PERM
d=int(sys.argv[1]); D=d; q=int(sys.argv[2])
F=[full(T,d) for T in family(d)]
def op(T):
    Y=np.zeros((D**3,D**3))
    for s in PERM:
        for t in PERM:
            for w in act(T,s,t): Y[np.ravel_multi_index(w[3:],(D,)*3),np.ravel_multi_index(w[:3],(D,)*3)]+=1/36
    return Y
Ys=[op(T) for T in F]
isH=lambda T:any(all((w[3+pi[i]]-w[i])%q==0 for w in T for i in range(3)) for pi in PERM)
low=lambda T:any(all(w[i]==w[3+j] for w in T) for i in range(3) for j in range(3))
def herm(L): return [Y+Y.T for Y in L]
def orth(base,L):
    out=[]
    for Y in L:
        for B in base+out: Y=Y-np.sum(B*Y)*B
        n=np.sqrt(np.sum(Y*Y))
        if n>1e-8: out.append(Y/n)
    return out
Lo=orth([],herm([Y for Y,T in zip(Ys,F) if low(T)])); S=orth(Lo,herm([Y for Y,T in zip(Ys,F) if isH(T)])); O=orth(Lo+S,herm(Ys))
print("lower",len(Lo),"S",len(S),"O",len(O))
E2=np.zeros((D,2*D),complex); E2[np.arange(D),np.arange(D)]=1; E2[np.arange(D),D+np.arange(D)]=1j
perms=list(itertools.permutations(range(6)))
def realT(Y):
    Y=Y.reshape((D,)*6)            # out i1 i2 i3, in j1 j2 j3 ; f = sum conj(z_i) Y z_j
    C=np.einsum('ia,jb,kc,ld,me,nf,ijklmn->abcdef',E2.conj(),E2.conj(),E2.conj(),E2,E2,E2,Y,optimize=True)
    T=sum(np.transpose(C,p) for p in perms)/720
    assert np.abs(T.imag).max()<1e-12; return T.real
def Wv(a,b): M=np.zeros((D,D),complex); x=np.arange(D); M[(x+a)%D,x]=np.exp(2j*np.pi*b*x/D); return M
divs=[s for s in range(2,d+1) if d%s==0]
def frac(Y):   # operator-level sector shares of the (ket1,bra1) flattening
    Y=Y.reshape(D,D*D,D,D*D); out={}
    for s in divs:
        tot=0
        for a in range(D):
            for b in range(D):
                o=np.lcm(D//np.gcd(a,D),D//np.gcd(b,D))
                if o!=s: continue
                c=np.einsum('ji,iajb->ab',Wv(a,b).conj().T,Y); tot+=np.sum(np.abs(c)**2)/D
        out[s]=tot/np.sum(Y*Y)
    return out
N={s:sum(1 for a in range(D) for b in range(D) if np.lcm(D//np.gcd(a,D),D//np.gcd(b,D))==s) for s in divs}
rng=np.random.default_rng(0)
All=S+O
for nm,L in (("S",S),("O",O),("combo",[sum(c*Y for c,Y in zip(rng.normal(size=len(All)),All))] if All else [])):
    for Y in L[:3]:
        Y=Y/np.sqrt(np.sum(Y*Y))
        T=realT(Y); K=T.reshape(4*D*D,-1); ev=np.sort(np.linalg.eigvalsh(K@K.T))[::-1]/np.sum(T*T)
        f=frac(Y); pred=sorted([0.6*f[s]/N[s] for s in f],reverse=True)
        print(nm,"top eigenvalues",np.round(ev[:6],5),"predicted charge-0 values",np.round(pred,5),"charge-0 total share",round(sum(0.6*f[s] for s in f),4))
