#!/usr/bin/env python3
"""Exact verifier for the n-particle certificates.  Python 3.8+ standard library, plus g++ for the large sums.

  python3 -B verify.py blocks.json            all records
  python3 -B verify.py blocks.json 6 9        only d = 6 and d = 9
  python3 -B verify.py --pure blocks.json 4   no compiler: the same sums in Python integers (slow for large d)

State: Psi = tensor product of blocks, block j repeated power_j times,
       block = sum_s sign_s  a_{1,s} (x) ... (x) a_{F,s},   a_{f,s} in Z^d / 2^bits.
Proves that a point within rho (max norm, active coordinates only) of the centre satisfies
t_T(Psi) = tau_T |Psi|^6 exactly for every test T."""
import sys, json, itertools, os, subprocess, tempfile
from fractions import Fraction as Q
from math import gcd, prod
PERM=list(itertools.permutations(range(3)))
HERE=os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- tests
def family(d):
    """All T_{M,z} as frozensets of the d^2 rows (A,B) with A_3 = 0.  T is invariant under adding (1,...,1)."""
    fam=set(); unit={}
    for r,s in itertools.product(range(d),repeat=2):
        if gcd(gcd(r,s),d)==1:
            for t in range(d):
                u=next((u for u in range(d) if (r*u-s*t-1)%d==0),None)
                if u is not None: unit[r,s]=(t,u); break
    for e1 in range(1,d+1):
        if d%e1: continue
        for e2 in range(e1,d+1,e1):
            if d%e2: continue
            seen=set()
            for (r,s),(t,u) in unit.items():
                M=frozenset(((e1*x*r+e2*y*t)%d,(e1*x*s+e2*y*u)%d) for x in range(d//e1) for y in range(d//e2))
                if M in seen: continue
                seen.add(M)
                for z in range(d//e2):
                    T=[]
                    for x in range(d//e1):
                        for y in range(d//e2):
                            a=(e1*x*r+e2*y*t)%d; b=(e1*x*s+e2*y*u)%d
                            for k in range(e1):
                                w1=z*(e2//e1)*y+(d//e1)*k                   # e1 w1 = z e2 y
                                for l in range(e2):
                                    w2=-z*x+(d//e2)*l                       # e2 w2 = -z e2 x
                                    q1=u*w1-s*w2; q2=r*w2-t*w1              # (w1,w2) = g (q1,q2)
                                    i=(q1-a)%d; j=(q2-a-b)%d
                                    T.append((i,j,0,(i+a)%d,(j+b)%d,(-a-b)%d))
                    T=frozenset(T); assert len(T)==d*d; fam.add(T)
    return fam
def B(d):
    r,p=1,2
    while d>1:
        k=0
        while d%p==0: d//=p; k+=1
        if k: r*=1+sum((l+1)*p**l+l*p**(l-1) for l in range(1,k+1))
        p+=1
    return r
def shifted(d,rows): return frozenset(tuple((v-w[2])%d for v in w) for w in rows)
def representatives(d):
    """One test per class under permutations of inputs, of outputs, and exchange of the two (valid for real Psi)."""
    fam=sorted(family(d),key=sorted); assert len(fam)==len(set(fam))==B(d); left=set(fam); out=[]
    for T in fam:
        if T not in left: continue
        for p in PERM:
            for q in PERM:
                left.discard(shifted(d,[(w[p[0]],w[p[1]],w[p[2]],w[3+q[0]],w[3+q[1]],w[3+q[2]]) for w in T]))
                left.discard(shifted(d,[(w[3+p[0]],w[3+p[1]],w[3+p[2]],w[q[0]],w[q[1]],w[q[2]]) for w in T]))
        f=[d*sum(all(w[p[k]]==w[3+k] for k in range(3)) for w in T) for p in PERM]
        if max(f)<d**3: out.append((sorted(T),f))          # otherwise the test is |Psi|^6 = |Psi|^6
    return out
def tau(d,n,f): D=d**n; return Q(sum(x**n for x in f),D*(D+1)*(D+2))

# ---------------------------------------------------------------- exact sums
def isprime(n):
    if n<2 or any(n%q==0 and n!=q for q in (2,3,5,7,11,13,17,19,23,29,31,37)): return False
    s=0; t=n-1
    while t%2==0: t//=2; s+=1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):           # deterministic below 3.3e24
        if n==a: return True
        x=pow(a,t,n)
        if x in (1,n-1): continue
        for _ in range(s-1):
            x=x*x%n
            if x==n-1: break
        else: return False
    return True
PRIMES=[]
def primes(k):
    c=PRIMES[-1]-2 if PRIMES else 2**50-1
    while len(PRIMES)<k:
        if isprime(c): PRIMES.append(c)
        c-=2
    return PRIMES[:k]
LANES=32
def sums_fast(d,reps,c,fac,grad):
    S=len(c); F=len(fac); u=max(abs(x) for a in fac for v in a for x in v)
    bound=2*S**6*(d**3*u**6)**F*(6 if grad else 1)          # |t| and |dt| (integers) are below bound/2
    k=1
    while prod(primes(k*LANES))<=2*bound: k+=1
    P=primes(k*LANES); res=[None]*k
    head=' '.join(map(str,c)); rows='\n'.join(' '.join(str(v) for w in T for v in w) for T,_ in reps)
    exe=os.path.join(HERE,'sums')
    if not os.path.exists(exe): subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-fopenmp','-o',exe,exe+'.cpp'],check=True)
    for b in range(k):
        p=P[b*LANES:(b+1)*LANES]
        vec='\n'.join(' '.join(str(x%q) for q in p) for a in fac for v in a for x in v)
        r=subprocess.run([exe],input=f"{d} {len(reps)} {S} {F} {int(grad)}\n{' '.join(map(str,p))}\n{head}\n{vec}\n{rows}\n",capture_output=True,text=True,check=True).stdout.split('\n')
        res[b]=[list(map(int,l.split())) for l in r if l]
    M=prod(P); co=[(M//q)*pow(M//q,-1,q) for q in P]; out=[]
    for T in range(len(reps)):
        L=[res[b][T] for b in range(k)]; cnt=len(L[0])//LANES; vals=[]
        for j in range(cnt):
            x=sum(co[b*LANES+i]*L[b][j*LANES+i] for b in range(k) for i in range(LANES))%M
            x=x-M if x>M//2 else x; assert abs(x)<=bound; vals.append(x)
        out.append((vals[0],vals[1:]))
    return out
def sums_pure(d,reps,c,fac,grad):
    S=len(c); F=len(fac); out=[]
    for T,_ in reps:
        rows=[tuple((v+x)%d for v in w) for w in T for x in range(d)]; t=0; G=[[[0]*d for _ in range(S)] for _ in range(F)]
        for r in itertools.product(range(S),repeat=6):
            sg=prod(c[k] for k in r); g=[];D=[]
            for a in fac:
                p0,p1,p2,p3,p4,p5=(a[k] for k in r); s=0; h=[[0]*d for _ in range(6)]
                for i0,i1,i2,i3,i4,i5 in rows:
                    x0,x1,x2,x3,x4,x5=p0[i0],p1[i1],p2[i2],p3[i3],p4[i4],p5[i5]
                    l2=x0*x1; l3=l2*x2; u4=x4*x5; u3=x3*u4; s+=l3*u3
                    if grad:
                        u2=x2*u3; h[0][i0]+=x1*u2; h[1][i1]+=x0*u2; h[2][i2]+=l2*u3; l4=l3*x3; h[3][i3]+=l3*u4; h[4][i4]+=l4*x5; h[5][i5]+=l4*x4
                g.append(s); D.append(h)
            t+=sg*prod(g)
            if grad:
                for f in range(F):
                    w=sg*prod(g[h] for h in range(F) if h!=f)
                    for k in range(6):
                        for y in range(d): G[f][r[k]][y]+=w*D[f][k][y]
        out.append((t,[x for a in G for v in a for x in v] if grad else []))
    return out
SUMS=sums_fast

# ---------------------------------------------------------------- one record
def norm(c,fac,grad):
    S=len(c); ip=[[[sum(x*y for x,y in zip(v,w)) for w in a] for v in a] for a in fac]; F=len(fac)
    nn=sum(c[r]*c[s]*prod(g[r][s] for g in ip) for r in range(S) for s in range(S))
    if not grad: return nn,[]
    dn=[2*c[r]*sum(c[s]*prod(ip[h][r][s] for h in range(F) if h!=f)*fac[f][s][y] for s in range(S)) for f in range(F) for r in range(S) for y in range(len(fac[f][0]))]
    return nn,dn
def data(rec,reps,grad):
    """Q_T - 1 (exact) and the Jacobian of L_T = log Q_T with respect to all coordinates, as (numerator, denominator) data."""
    d,n=rec['d'],rec['n']; bl=[(b['power'],b['signs'],[[[int(x) for x in v] for v in a] for a in b['factors']]) for b in rec['blocks']]
    assert sum(pw*len(fac) for pw,_,fac in bl)==n and all(abs(x)==1 for _,c,_ in bl for x in c) and all(len(v)==d for _,c,fac in bl for a in fac for v in a) and all(len(a)==len(c) for _,c,fac in bl for a in fac)
    val=[]
    for pw,c,fac in bl: val.append((pw,fac,SUMS(d,reps,c,fac,grad),norm(c,fac,grad)))
    res=[]
    for T,(_,f) in enumerate(reps):
        q=1/tau(d,n,f)
        for pw,fac,t,(nn,_) in val: assert t[T][0]>0 and nn>0; q*=Q(t[T][0],nn**3)**pw
        res.append(q-1)
    return bl,val,res
def check(rec,reps,verbose=True):
    d,n,bits=rec['d'],rec['n'],rec['bits']; S2=1<<bits; m=len(reps); act=rec['active']; rho=Q(1,1<<rec['rho_bits'])
    bl,val,res=data(rec,reps,True); size=sum(len(a)*d for _,_,fac in bl for a in fac)
    assert len(act)==m==len(set(act)) and all(0<=a<size for a in act)
    eps=max(abs(x) for x in res); assert eps<Q(1,2)         # then |log(1+x)| <= 2|x|
    FX=100; J=[]                                             # entries of J rounded down to multiples of 2^-FX (error < 2^-FX per block)
    for T in range(m):
        row=[]
        for pw,fac,t,(nn,dn) in val:
            tv,tg=t[T]
            row+=[(pw*S2*(g*nn-3*h*tv)<<FX)//(tv*nn) for g,h in zip(tg,dn)]
        J.append([row[a] for a in act])
    C=[[int(x) for x in r] for r in rec['C']]; CB=rec['C_bits']; assert len(C)==m and all(len(r)==m for r in C)
    one=1<<(FX+CB); normC=Q(max(sum(abs(x) for x in r) for r in C),1<<CB)
    defect=Q(max(sum(abs((one if i==j else 0)-sum(C[i][k]*J[k][j] for k in range(m))) for j in range(m)) for i in range(m)),one)+normC*m*Q(1,1<<FX)
    H=0
    for T in range(m):
        h=0
        for pw,fac,t,(nn,_) in val:
            F=len(fac); S=len(fac[0]); u=Q(max(abs(x) for a in fac for v in a for x in v),S2)+rho
            M=S**6*(d**3*u**6)**F; a=6*F; N=S*S*(d*u*u)**F; e=2*F          # values and degrees with all coordinates equal to u
            tl=Q(t[T][0],S2**a)-rho*a*M/u; nl=Q(nn,S2**e)-rho*e*N/u; assert tl>0 and nl>0
            h+=pw*(a*(a-1)*M/(u*u*tl)+(a*M/(u*tl))**2+3*e*(e-1)*N/(u*u*nl)+3*(e*N/(u*nl))**2)
        H=max(H,h)
    move=normC*2*eps; var=normC*H*rho; ok=move<=rho/4 and defect+var<Q(1,2)
    if verbose: print(f"{'PASS' if ok else 'FAIL'} d={d} n={n} equations={m} move/rho={float(move/rho):.1e} defect={float(defect):.1e} variation={float(var):.1e}",flush=True)
    return ok
if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions must be enabled')
    a=sys.argv[1:]
    if '--pure' in a: SUMS=sums_pure; a.remove('--pure')
    recs=json.load(open(a[0])); only=[int(x) for x in a[1:]]; todo=[r for r in recs if not only or r['d'] in only]; cache={}; good=0
    for r in todo:
        if r['d'] not in cache: cache[r['d']]=representatives(r['d'])
        good+=check(r,cache[r['d']])
    print(('ALL PASS ' if good==len(todo) else 'FAILURES ')+f'{good}/{len(todo)}'); sys.exit(good!=len(todo))
