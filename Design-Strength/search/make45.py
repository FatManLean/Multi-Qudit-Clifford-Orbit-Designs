"""floating-point solution -> exact record"""
import sys, json, pickle, numpy as np, scipy.linalg as sl, os
from fractions import Fraction as Q
import verify45 as V
from math import log2, ceil
def rational_relations(cl,p,t,sel=None):
    """n = 1: choose independent tests and express the others exactly"""
    mon=[V.monomials(V.points(T,p),p,t) for T,_ in cl]; nm=V.norm_monomials(p,t); keys=sorted({k for m in mon+[nm] for k in m})
    rows=[[Q(m.get(k,0)) for k in keys] for m in [nm]+mon]; keep=[0]; rel={}
    def solve(vs,b):
        A=[[v[i] for v in vs]+[b[i]] for i in range(len(b))]; piv=[]; r=0
        for c in range(len(vs)):
            k=next((i for i in range(r,len(A)) if A[i][c]),None)
            if k is None: return None
            A[r],A[k]=A[k],A[r]; A[r]=[x/A[r][c] for x in A[r]]
            for i in range(len(A)):
                if i!=r and A[i][c]: f=A[i][c]; A[i]=[x-f*y for x,y in zip(A[i],A[r])]
            piv.append(c); r+=1
        if any(A[i][-1] for i in range(r,len(A))): return None
        return [A[i][-1] for i in range(r)]
    for j in range(1,len(rows)):
        s=solve([rows[k] for k in keep],rows[j])
        if s is None: keep.append(j)
        else: rel[j-1]=s
    out={}
    for j in rel: out[str(j)]=[str(x) for x in solve([rows[k] for k in keep],rows[j+1])]
    return [k-1 for k in keep if k],out
def make(p,n,t,z):
    cl,_=V.classes(t,p); cplx=np.iscomplexobj(z) and np.abs(z.imag).max()>1e-9
    keep,rel=rational_relations(cl,p,t) if n==1 else (list(range(len(cl))),{})
    x=np.concatenate([z.real.ravel(),z.imag.ravel()]) if cplx else z.real.ravel(); D=p**n; m=len(keep); bits=260
    P=[int(round(float(v)*2**52))<<(bits-52) for v in x]; spl=lambda P:[P[:D],P[D:]] if cplx else [P]; S=1<<bits
    rows=[V.index_rows(V.points(cl[i][0],p),p,n) for i in keep]; w=[1/V.tau(cl[i][1],t,p,n) for i in keep]
    def ev(P):
        N=sum(v*v for v in P); F=[];J=[]
        for r,ww in zip(rows,w):
            s,g=V.value_grad(r,spl(P),t,cplx); F.append((ww*s-N**t)/S**(2*t)); J.append([float((ww*g[a]-2*t*N**(t-1)*P[a])/S**(2*t-1)) for a in range(len(P))])
        return F,np.array(J)
    F,J=ev(P); _,_,pv=sl.qr(J,pivoting=True); act=sorted(int(a) for a in pv[:m]); Ci=np.linalg.inv(J[:,act]); CB=60
    C=[[int(round(v*2**CB)) for v in r] for r in Ci]
    for it in range(12):
        st=[sum(Q(C[i][k],1<<CB)*F[k] for k in range(m)) for i in range(m)]
        if max(map(abs,st))<Q(1,2**130): break
        for i,a in enumerate(act): P[a]-=round(st[i]*S)
        F,_=ev(P)
    return dict(p=p,n=n,t=t,bits=bits,rho_bits=100,P=[[str(v) for v in r] for r in spl(P)],keep=keep,relations=rel,active=act,C_bits=CB,C=[[str(v) for v in r] for r in C])
if __name__=='__main__':
    out='certs45.json'; recs=json.load(open(out)) if os.path.exists(out) else []; cache={}
    for a in sys.argv[1:]:
        p,t,n,kind=a.split(','); p,t,n=int(p),int(t),int(n); sols=pickle.load(open(f'sol_{p}_{t}_{n}_{kind}.pkl','rb'))
        r=make(p,n,t,np.array(sols[0])); 
        if V.check(r,cache): recs=[q for q in recs if (q['p'],q['n'],q['t'])!=(p,n,t)]+[r]; json.dump(recs,open(out,'w'))
