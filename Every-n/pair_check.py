"""Checks of pair_shares.py, pair_graphs.cpp and pair_bound.py (Section 10 of Every-n.pdf).  Needs NumPy, SciPy, mpmath, g++.
  python3 -B pair_check.py        (a few minutes)
1 two-pair shares against a direct projection of the operators, one particle
2 the graph programs count every matching once
3 one particle, d = 4: every first-order graph contracted exactly on the real tensors, against its bound
4 bounds on variances for n = 2, d = 10 and 15, against the sampled variances in audit/audit-log.txt"""
import itertools, math, numpy as np
from fractions import Fraction as Fr
from math import comb, factorial, prod
import pair_shares as PS, pair_bound as PB
from pair_bound import lib, ptr, ints, even_graphs
from refined_graphs import pm, graphs2
from refined_sectors import full, act, PERM
from verify import family
ok=True
def weyl(D,a,b): M=np.zeros((D,D),complex); x=np.arange(D); M[(x+a)%D,x]=np.exp(2j*np.pi*b*x/D); return M
def compressed(T,d,c):
    P=list(itertools.permutations(range(c))); Y=np.zeros((d**c,d**c)); sh=(d,)*c
    for s in P:
        for t in P:
            for w in T: Y[np.ravel_multi_index([w[c+i] for i in t],sh),np.ravel_multi_index([w[i] for i in s],sh)]+=1/len(P)**2
    return Y
print("1. two-pair shares")
for (cA,cB) in ((4,1),(2,3),(8,1)):
    d=cA*cB; S=PS.Split(cA,cB); g2=PS.gram2(S,1,2); K=len(S.allr); crt=lambda x,y:next(v for v in range(d) if v%cA==x%cA and v%cB==y%cB)
    Ys=[compressed([tuple(crt(x,y) for x,y in zip(a,b)) for a in S.A.F[ua] for b in S.B.F[ub]],d,3).reshape((d,)*6) for ua,ub in S.allr]
    W=np.array([weyl(d,a,b).conj() for a in range(d) for b in range(d)]); od=np.array([d//math.gcd(math.gcd(a,b),d) for a in range(d) for b in range(d)])
    C=[np.einsum('vil,wjm,ijklmn->vwkn',W,W,Y,optimize=True)/d for Y in Ys]; worst=0
    for s in S.divs:
        G=np.array([[np.real(np.vdot(x[od==s][:,od==2],y[od==s][:,od==2])) for y in C] for x in C]); E=np.array([[float(Fr(v,1296*d*d)) for v in r] for r in g2[s]]); worst=max(worst,abs(G-E).max())
    print(f"   d={d}: {K} operators, largest difference {worst:.1e}"); ok&=worst<1e-12
print("2. counts of matchings")
L=np.ones((1,7,3)); F1=np.ones((1,2)); F=np.ones((2,1,27)); O=np.ones((1,27,8,3)); out=np.zeros(3); nt=1
for ls in ((6,6),(4,6),(6,6,6),(6,4,6),(4,4,6,6)):
    k=len(ls)-1; ty=ints([0]*(k+1)); u=(ls[0]-k,)+tuple(x-1 for x in ls[1:]); lib.enumerate_all(k,2,ty,ints(ls),1,ptr(F),ptr(O),ptr(L),ptr(F1),ptr(out)); a=out[2]==pm(u+u)
    s=lib.split_all(k,ty,ints(ls),1,ptr(L),ptr(F1)); b=abs(s/(pm(u+u)-pm(u)**2)-1)<1e-12; ok&=a and b; print("  ",ls,"all matchings",a,", split into two copies",b)
for ls in ((6,)*5,(6,)*6,(6,)*7):
    k=len(ls)-1; u=(6-k,)+(5,)*k; b=abs(lib.split_all(k,ints([0]*(k+1)),ints(ls),1,ptr(L),ptr(F1))/(pm(u+u)-pm(u)**2)-1)<1e-12; ok&=b; print("  ",ls,"split into two copies",b)
print("3. exact contractions, d=4, n=1")
d=D=4; E2=np.zeros((D,2*D),complex); E2[np.arange(D),np.arange(D)]=1; E2[np.arange(D),D+np.arange(D)]=1j
def real(Y,c):
    Y=Y.reshape((D,)*(2*c)); A='ijklmn'[:2*c]; X='abcdef'[:2*c]; C=np.einsum(','.join(a+b for a,b in zip(A,X))+','+A+'->'+X,*([E2.conj()]*c+[E2]*c),Y,optimize=True)
    T=sum(np.transpose(C,p) for p in itertools.permutations(range(2*c))); assert abs(T.imag).max()<1e-9; return T.real/np.linalg.norm(T.real)
def orth(base,L):
    out=[]
    for Y in L:
        for _ in range(2):
            for B in base+out: Y=Y-np.real(np.vdot(B,Y))*B
        n=np.linalg.norm(Y)
        if n>1e-7: out.append(Y/n)
    return out
herm=lambda Y:[Y+Y.conj().T,1j*(Y-Y.conj().T)]; low=lambda T:any(all(w[i]==w[3+j] for w in T) for i in range(3) for j in range(3))
six=[(compressed(full(T,d),d,3),low(full(T,d))) for T in family(d)]; Lo=orth([],[h for Y,l in six if l for h in herm(Y)]); H6=orth(Lo,[h for Y,l in six for h in herm(Y)])
Pi=compressed([(a,b,a,b) for a in range(d) for b in range(d)],d,2); Ae=lambda e:Pi@sum(np.kron(weyl(d,a,b),weyl(d,a,b).conj().T) for a in range(0,d,e) for b in range(0,d,e))@Pi
H4=orth(orth([],[Pi]),[h for e in (1,2,4) for h in herm(Ae(e))]); T,Dn,tab=PB.tables(4,1,1,bounds=(Fr(2),Fr(4))); names,nt,F,O,L,Fro=tab
cl={'A6':[real(Y,3) for Y in H6],'A4':[real(Y,2) for Y in H4]}; assert {t:len(v) for t,v in cl.items()}=={t:v['M'] for t,v in T.items()}      # both see the order-2 sector
worst=0; tight=0; ng=0
for ty in itertools.product(cl,repeat=2):
    ls=tuple(int(t[1]) for t in ty); ev={tuple(map(tuple,M.tolist())) for M,_ in even_graphs(ls,2)}; ti=ints([names.index(t) for t in ty])
    for M,_ in graphs2(ls,2):
        A=np.array(M,np.int8); b=lib.pairs_one(1,2,ti,ints(ls),nt,ptr(F),ptr(O),ptr(A)) if M in ev else lib.plain_one(1,2,ti,ints(ls),nt,ptr(L),ptr(Fro),ptr(A))
        legs=[[] for _ in range(4)]; q=0
        for i in range(4):
            for j in range(i):
                for _ in range(M[i][j]): legs[i].append(q); legs[j].append(q); q+=1
        args=[z for v in range(4) for z in (np.array(cl[ty[v%2]]),[40+v%2]+legs[v])]; x=abs(float(np.einsum(*args,[],optimize=np.einsum_path(*args,[],optimize=('greedy',2**27))[0])))
        ng+=1; worst=max(worst,x/b); tight+=x/b>1-1e-9
print(f"   {ng} graphs, largest ratio exact/bound {worst:.6f}, attained by {tight} graphs"); ok&=worst<=1+1e-9
print("4. variances for n=2 (blocks result;input), sampled values from audit/audit-log.txt")
for cA,cB,s2,smp in ((2,5,2,dict(zip(('AA','AB','BA','BB'),(1.9762,.0678,.1019,1.0676)))),(3,5,3,dict(zip(('AA','AB','BA','BB'),(1.8044,.0905,.1169,.7454))))):
    T,Dn,tab=PB.tables(cA,cB,2,s2); names,nt,F,O,L,Fro=tab; v={}
    for x in names:
        for y in names:
            ls=(T[x]['l'],T[y]['l']); lib.enumerate_all(1,2,ints([names.index(x),names.index(y)]),ints(ls),nt,ptr(F),ptr(O),ptr(L),ptr(Fro),ptr(out)); v[x[0]+y[0]]=v.get(x[0]+y[0],0)+(out[0]+out[1])*ls[0]**2/(factorial(ls[0])*factorial(ls[1]))
    print(f"   d={cA*cB}: "+", ".join(f"{b[0]};{b[1]} sampled {smp[b]} bound {v[b]:.2f}" for b in smp)); ok&=all(v[b]>smp[b] for b in smp)
print("ALL OK" if ok else "FAILURE")
