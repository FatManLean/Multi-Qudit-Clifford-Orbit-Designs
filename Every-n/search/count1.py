# n=1: number M(d) of independent degree-3 tests on pure states = dim of the commutant on Sym^3 = (1/|G|) sum |chi_Sym3|^2,
# via M = (1/36) sum_{s,t in S3} prod_{p^a||d} Tr(L_s R_t on A_{p^a}).
import numpy as np, itertools, math
P=list(itertools.permutations(range(3)))
def cyc(p):
    seen=set();c=[]
    for i in range(3):
        if i in seen: continue
        k=0;j=i
        while j not in seen: seen.add(j);j=p[j];k+=1
        c.append(k)
    return tuple(sorted(c))
def local(q,p):
    # average over the group of chi_s(g) conj chi_t(g): chi_s(g)=prod tr(g^cycle). Build group = Weyl x SL2 by enumeration
    d=q; w=np.exp(2j*np.pi/d); x=np.arange(d)
    F=w**(np.outer(x,x)%d)/math.sqrt(d)
    S=np.exp(1j*np.pi*x*x/d) if d%2==0 else w**((x*(x+1)//2)%d)
    # enumerate SL2(Z_d) reps by BFS with matrices, then average over displacements exactly through all d^2
    def mm(A,B): return tuple((A[i]*B[j]+A[i+1]*B[j+2])%d for i in (0,2) for j in (0,1))
    gs=[((0,d-1,1,0),F),((1,0,1,1),np.diag(S))]
    st=[((1,0,0,1),np.eye(d,dtype=complex))]; seen={(1,0,0,1)}
    types=[(1,1,1),(1,2),(3,)]; acc=np.zeros((3,3)); cnt=0
    while st:
        A,U=st.pop()
        # all displacements: X^a Z^b U ; need tr g, tr g^2, tr g^3
        G=np.empty((d*d,d,d),complex); k=0
        for a in range(d):
            Ua=np.roll(U,a,0)
            for b in range(d): G[k]=(w**((b*x)%d))[:,None]*Ua; k+=1
        t1=np.trace(G,axis1=1,axis2=2); G2=G@G; t2=np.trace(G2,axis1=1,axis2=2); t3=np.einsum('kij,kji->k',G2,G)
        c=np.stack([t1**3,t1*t2,t3]); acc+=(c@c.conj().T).real; cnt+=d*d
        for B,V in gs:
            C=mm(B,A)
            if C not in seen: seen.add(C); st.append((C,V@U))
    return acc/cnt
mult={0:1,1:3,2:2}
tabs={}
for q,p in [(2,2),(4,2),(8,2),(3,3),(9,3),(5,5),(7,7),(11,11),(13,13)]:
    # tables depend on s,t only through... characters chi_s depend on cycle type of s
    tabs[q]=local(q,p); print(q,np.round(tabs[q],6).tolist())
def M(fac):
    tot=0
    for i in range(3):
        for j in range(3): tot+=mult[i]*mult[j]*math.prod(tabs[q][i,j] for q in fac)
    return tot/36
for f in ([2,3],[4],[8],[9],[4,3],[2,3,5],[8,3]): print(f,round(M(f),6))
import pickle; pickle.dump(tabs,open('tabs.pkl','wb'))
