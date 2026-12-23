"""Independent numerical check (NumPy, SciPy), python3 -B crosscheck.py.  Does not use the test family of the note.
(1) d=4,6 with n=2: orbits of label pairs are found by breadth-first closure under symplectic transvections, and every
    orbit sum of <W_v><W_w><(W_v W_w)^+> is compared with its Haar average from cycle traces.
(2) n=1: the full Clifford orbit is generated from X,Z,F,S and its third frame potential is compared with Haar."""
import numpy as np, json, itertools, sys
from math import comb
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
def vec(rec):
    S=1<<rec['bits']; f=lambda v:np.array([int(x)/S for x in v]); out=np.ones(1)
    if rec['n']==1: out=f(rec['P'][0])
    else:
        for b in rec['blocks']:
            w=0
            for s,c in enumerate(b['signs']):
                v=np.ones(1)
                for a in b['factors']: v=np.kron(v,f(a[s]))
                w=w+c*v
            for _ in range(b['power']): out=np.kron(out,w)
    return out/np.linalg.norm(out)
def pairs(psi,d,n):
    k=2*n;N=d**k;D=d**n; lab=np.array(list(itertools.product(range(d),repeat=k))); pw=d**np.arange(k-1,-1,-1)
    gens=list(np.eye(k,dtype=int))
    for i in range(n-1):
        for o in (0,n): e=np.zeros(k,int); e[o+i]=e[o+i+1]=1; gens.append(e)
    M=N*N; idx=np.arange(M); a,b=idx//N,idx%N; G=None
    for t in gens:
        s=(lab[:,:n]@t[n:]-lab[:,n:]@t[:n])%d; m=((lab+s[:,None]*t)%d)@pw
        A=coo_matrix((np.ones(M,np.int8),(idx,m[a]*N+m[b])),shape=(M,M)).tocsr(); G=A if G is None else G+A
    nO,O=connected_components(G,directed=False); del G
    xs=np.array(list(itertools.product(range(d),repeat=n))); px=d**np.arange(n-1,-1,-1); w=np.exp(2j*np.pi/d)
    u,v=lab[:,:n],lab[:,n:]; e=np.array([np.conj(psi[((xs+u[i])%d)@px])@(w**((xs@v[i])%d)*psi) for i in range(N)])
    c=((lab[a]+lab[b])%d)@pw; f=w**((-(v[a]*u[b]).sum(1))%d); q=e[a]*e[b]*np.conj(e[c])*f
    t=(D**3*((a==0)&(b==0))+D*D*(1.*(c==0)+(a==0)+(b==0))+D+D*w**(((v[b]*u[a]).sum(1)-(v[a]*u[b]).sum(1))%d))/(D*(D+1)*(D+2))
    bc=lambda z:np.bincount(O,z.real,nO)+1j*np.bincount(O,z.imag,nO)
    return nO,np.abs(bc(q)-bc(t)).max()/np.abs(bc(t)).max(), np.abs((bc(q)-bc(t))/np.sqrt(np.bincount(O))).max()
def orbit(psi,d):
    w=np.exp(2j*np.pi/d);x=np.arange(d);F=w**(np.outer(x,x)%d)/np.sqrt(d)
    S=np.diag(np.exp(1j*np.pi*x*x/d) if d%2==0 else np.exp(1j*np.pi*x*(x+1.)/d))
    G=[np.roll(np.eye(d),1,0),np.diag(w**x),F,S]
    key=lambda v:v*np.exp(-1j*np.angle(v[np.argmax(np.abs(v)>.02)])); h=lambda v:tuple(np.round(np.r_[v.real,v.imag]*1e5+.137).astype(int))
    v=key(psi.astype(complex)); seen={h(v):v}; st=[v]
    while st:
        v=st.pop()
        for g in G:
            u=key(g@v);k=h(u)
            if k not in seen: seen[k]=u;st.append(u)
    return np.array(list(seen.values()))
if __name__=="__main__":
    recs=json.load(open('single.json'))+json.load(open('blocks.json'))
    for r in recs:
        d,n=r['d'],r['n']
        if (d,n) in ((4,2),(6,2)):
            p=vec(r); bad=p+1e-3*np.random.default_rng(0).normal(size=len(p)); bad/=np.linalg.norm(bad)
            o=pairs(p,d,n); print(f"d={d} n={n} orbits of label pairs {o[0]}  largest deviation from Haar = {o[2]:.1e}  perturbed state = {pairs(bad,d,n)[2]:.1e}",flush=True)
        if n==1 and d in (4,8,9,12):
            p=vec(r); O=orbit(p,d); z=(np.abs(O@p)**6).mean()*comb(d+2,3)-1; print(f"d={d} n=1 rays {len(O)}  third frame potential / Haar - 1 = {z:.1e}",flush=True)
