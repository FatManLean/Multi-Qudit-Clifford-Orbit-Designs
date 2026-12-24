#!/usr/bin/env python3
"""Exact verifier: single Clifford orbits that are projective 4- and 5-designs (n qudits, local dimension p an odd prime).
Python standard library only.      python3 -B verify45.py certs45.json [--quick]

For every record it proves, in exact integer arithmetic, that a point within rho (max norm, active coordinates only) of the
recorded centre satisfies  t_T(Psi) = tau_T |Psi|^(2t)  for every stochastic Lagrangian subspace T of F_p^(2t).
By Gross, Nezami and Walter (Schur-Weyl duality for the Clifford group) this is equivalent to: the orbit is an exact t-design."""
import sys, json, itertools
from fractions import Fraction as Q
from math import prod

# ------------------------------------------------------------------ stochastic Lagrangian subspaces
def rref(rows,p):
    rows=[list(r) for r in rows]; out=[]; c=0; n=len(rows[0])
    while rows and c<n:
        k=next((i for i,r in enumerate(rows) if r[c]%p),None)
        if k is None: c+=1; continue
        r=rows.pop(k); iv=pow(r[c],-1,p); r=[x*iv%p for x in r]
        rows=[[(x-q[c]*y)%p for x,y in zip(q,r)] for q in rows]; out=[[(x-q[c]*y)%p for x,y in zip(q,r)] for q in out]; out.append(r); c+=1
    return tuple(map(tuple,out))
def subspaces(k,p):
    """all subspaces M of F_p^k, as reduced row echelon bases"""
    out=[]
    for r in range(k+1):
        for piv in itertools.combinations(range(k),r):
            free=[(i,j) for i in range(r) for j in range(piv[i]+1,k) if j not in piv]
            for v in itertools.product(range(p),repeat=len(free)):
                B=[[0]*k for _ in range(r)]
                for i,c in enumerate(piv): B[i][c]=1
                for (i,j),x in zip(free,v): B[i][j]=x
                out.append([tuple(b) for b in B])
    return out
def family(t,p):
    """The tests written as in the note: a = displacement in M (k = t-1), Z alternating on M, and the linear conditions b.q(A,a) + Z(a,b) = 0 for b in M.
    Each is returned as a reduced basis of T in F_p^(2t).  Checks: isotropic, contains (1,...,1), number = prod (p^i+1)."""
    fam=set(); k=t-1
    for M in subspaces(k,p):
        r=len(M); pairs=list(itertools.combinations(range(r),2))
        for z in itertools.product(range(p),repeat=len(pairs)):
            Z=[[0]*r for _ in range(r)]
            for (i,j),x in zip(pairs,z): Z[i][j]=x; Z[j][i]=-x%p
            # unknowns: A in F_p^t and coordinates s in F_p^r of the displacement a = s M.  Conditions, one for each basis vector m of M (coordinate l):
            #   sum_i m_i (A_i - A_t + sum_{i'<=i} a_i') + sum_l' Z[l'][l] s_l' = 0
            eqs=[]
            for l,m in enumerate(M):
                e=[0]*(t+r)
                for i in range(k):
                    e[i]+=m[i]; e[t-1]-=m[i]
                    for l2 in range(r): e[t+l2]+=m[i]*sum(M[l2][:i+1])
                for l2 in range(r): e[t+l2]+=Z[l2][l]
                eqs.append([x%p for x in e])
            R=rref(eqs,p) if eqs else (); piv=[next(j for j,x in enumerate(q) if x) for q in R]; free=[j for j in range(t+r) if j not in piv]; basis=[]
            for j in free:
                v=[0]*(t+r); v[j]=1
                for q,c in zip(R,piv): v[c]=-q[j]%p
                A=v[:t]; a=[sum(v[t+l]*M[l][i] for l in range(r))%p for i in range(k)]; a.append(-sum(a)%p)
                basis.append(A+[(x+y)%p for x,y in zip(A,a)])
            T=rref(basis,p); assert len(T)==t
            q=lambda v,w: (sum(x*y for x,y in zip(v[:t],w[:t]))-sum(x*y for x,y in zip(v[t:],w[t:])))%p
            assert all(q(v,w)==0 for v in T for w in T) and len(rref(list(T)+[[1]*(2*t)],p))==t
            fam.add(T)
    assert len(fam)==prod(p**i+1 for i in range(t-1)); return fam
def classes(t,p):
    """one representative per S_t x S_t class (t_T is constant on classes), without the class of the permutations"""
    fam=family(t,p); left=set(fam); gens=[]; out=[]; selfadj=True
    for off in (0,t):
        a=list(range(2*t)); a[off],a[off+1]=a[off+1],a[off]; gens.append(a)
        a=list(range(2*t)); a[off:off+t]=a[off+1:off+t]+[a[off]]; gens.append(a)
    for T in sorted(fam):
        if T not in left: continue
        cl={T}; todo=[T]
        while todo:
            X=todo.pop()
            for g in gens:
                Y=rref([[r[g[j]] for j in range(2*t)] for r in X],p)
                if Y not in cl: cl.add(Y); todo.append(Y)
        assert cl<=left; left-=cl; selfadj&=rref([r[t:]+r[:t] for r in T],p) in cl
        X=points(T,p); f=[sum(all(x[i]==x[t+s[i]] for i in range(t)) for x in X) for s in itertools.permutations(range(t))]
        if max(f)<p**t: out.append((T,f))
    return out,selfadj
def points(T,p): return [tuple(sum(c*r[j] for c,r in zip(co,T))%p for j in range(len(T[0]))) for co in itertools.product(range(p),repeat=len(T))]
def tau(f,t,p,n): D=p**n; return Q(sum(x**n for x in f),prod(D+i for i in range(t)))

# ------------------------------------------------------------------ exact values: Psi = x + i y with integer x, y (y absent for real states)
def index_rows(X,p,n):
    rows=[(0,)*len(X[0])]
    for _ in range(n): rows=[tuple(p*u+v for u,v in zip(r,x)) for r in rows for x in X]
    return rows
def value_grad(rows,P,t,cplx):
    D=len(P[0]); g=[0]*(D*(2 if cplx else 1)); s=0; x=P[0]
    if not cplx:
        for r in rows:
            v=[x[i] for i in r]; pre=[1]
            for a in v: pre.append(pre[-1]*a)
            s+=pre[-1]; su=1
            for k in range(2*t-1,-1,-1): g[r[k]]+=pre[k]*su; su*=v[k]
        return s,g
    y=P[1]; si=0
    for r in rows:
        v=[(x[i],y[i] if k<t else -y[i]) for k,i in enumerate(r)]; pre=[(1,0)]
        for a,b in v: c,d=pre[-1]; pre.append((c*a-d*b,c*b+d*a))
        s+=pre[-1][0]; si+=pre[-1][1]; su=(1,0)
        for k in range(2*t-1,-1,-1):
            c,d=pre[k]; a,b=su; re=c*a-d*b; im=c*b+d*a; i=r[k]; g[i]+=re; g[D+i]+=(-im if k<t else im); a2,b2=v[k]; su=(a*a2-b*b2,a*b2+b*a2)
    assert si==0; return s,g
def monomials(X,p,t):
    """polynomial of t_T for one qudit: multiset of the t unconjugated and of the t conjugated variables"""
    m={}
    for x in X: k=(tuple(sorted(x[:t])),tuple(sorted(x[t:]))); m[k]=m.get(k,0)+1
    return m
def norm_monomials(p,t):
    m={}
    for x in itertools.product(range(p),repeat=t): k=(tuple(sorted(x)),)*2; m[k]=m.get(k,0)+1
    return m
def check(rec,cache):
    p,n,t=rec['p'],rec['n'],rec['t']
    if (t,p) not in cache: cache[t,p]=classes(t,p)
    cl,selfadj=cache[t,p]; cplx=len(rec['P'])==2; assert selfadj                 # then every t_T is real
    keep=rec['keep']; assert sorted(keep+[int(k) for k in rec['relations']])==list(range(len(cl)))
    if rec['relations']:                                                          # dependent tests, one qudit only: exact polynomial identities
        assert n==1; mon=[monomials(points(T,p),p,t) for T,_ in cl]; nm=norm_monomials(p,t)
        for k,row in rec['relations'].items():
            q=[Q(x) for x in row]; tot={}; assert len(q)==1+len(keep)
            for co,m in zip(q,[nm]+[mon[i] for i in keep]):
                for w,v in m.items(): tot[w]=tot.get(w,0)+co*v
            assert {w:v for w,v in tot.items() if v}==mon[int(k)]
            assert q[0]+sum(a*tau(cl[i][1],t,p,n) for a,i in zip(q[1:],keep))==tau(cl[int(k)][1],t,p,n)
    P=[[int(v) for v in row] for row in rec['P']]; D=p**n; assert all(len(r)==D for r in P); S=1<<rec['bits']; rho=Q(1,1<<rec['rho_bits'])
    allx=[v for r in P for v in r]; act=rec['active']; m=len(keep); assert len(act)==m==len(set(act)) and all(0<=a<len(allx) for a in act)
    N=sum(v*v for v in allx); F=[]; J=[]; assert N>0
    for i in keep:
        T,f=cl[i]; w=1/tau(f,t,p,n); s,g=value_grad(index_rows(points(T,p),p,n),P,t,cplx)
        F.append((w*s-N**t)/S**(2*t)); J.append([(w*g[a]-2*t*N**(t-1)*allx[a])/S**(2*t-1) for a in act])
    C=[[Q(int(x),1<<rec['C_bits']) for x in r] for r in rec['C']]; assert len(C)==m and all(len(r)==m for r in C)
    move=max(abs(sum(C[i][k]*F[k] for k in range(m))) for i in range(m))
    defect=max(sum(abs((i==j)-sum(C[i][k]*J[k][j] for k in range(m))) for j in range(m)) for i in range(m))
    u=(2 if cplx else 1)*(Q(max(map(abs,allx)),S)+rho)                            # |x|+|y| <= u: values <= (D u^2)^t, second derivatives accordingly
    H=2*t*(2*t-1)*4*(D*u*u)**t/(u*u)*(max(1/tau(cl[i][1],t,p,n) for i in keep)+1)
    var=max(sum(map(abs,r)) for r in C)*H*rho; ok=move<=rho/4 and defect+var<Q(1,2)
    print(f"{'PASS' if ok else 'FAIL'} p={p} n={n} t={t} {'complex' if cplx else 'real'} equations={m} relations={len(rec['relations'])} move/rho={float(move/rho):.1e} defect={float(defect):.1e} variation={float(var):.1e}",flush=True)
    return ok
if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions must be enabled')
    todo=json.load(open(sys.argv[1])); 
    if '--quick' in sys.argv: todo=[r for r in todo if r['p']**(r['n']*r['t'])<20000]
    cache={}; good=sum(check(r,cache) for r in todo); print(('ALL PASS ' if good==len(todo) else 'FAILURES ')+f'{good}/{len(todo)}'); sys.exit(good!=len(todo))
