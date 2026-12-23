import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1")
from blk import *
import blk
class FS(BS):
    def __init__(s,d):
        super().__init__(d)
        import scipy.sparse as sp
        s.sc=[[sp.csr_matrix((np.ones(len(ix)),(ix[:,k],np.arange(len(ix)))),shape=(d,len(ix))) for k in range(6)] for ix in s.idx]
    def FJ(s,bl,lt,lim=None):
        d=s.d; r=-lt.copy(); JJ=[]
        for pw,c,fac in bl:
            S=len(c); CC=np.outer(c,c); G=[a@a.T for _,a in fac]; F=len(fac)
            W=CC*np.prod(G,0); nn=W.sum()
            if nn<=0: return None
            c3=np.einsum('i,j,k->ijk',c,c,c).ravel(); co=np.outer(c3,c3)
            dn=[2*(CC*np.prod([G[j] for j in range(F) if j!=i]+[np.ones_like(CC)],0))@fac[i][1] for i in range(F)]
            Jb=[np.empty((s.m,S*d)) for _ in fac]
            for t_i,ix in enumerate(s.idx):
                N=len(ix); st=[]
                for _,a in fac:
                    P=[a[:,ix[:,k]].T for k in range(6)]     # N x S
                    p12=(P[0][:,:,None]*P[1][:,None,:]).reshape(N,-1); A=(p12[:,:,None]*P[2][:,None,:]).reshape(N,-1)
                    p45=(P[3][:,:,None]*P[4][:,None,:]).reshape(N,-1); B=(p45[:,:,None]*P[5][:,None,:]).reshape(N,-1)
                    st.append((P,p12,A,p45,B,A.T@B))
                g=[x[5] for x in st]; t=(co*np.prod(g,0)).sum()
                if t<=0: return None
                r[t_i]+=pw*np.log(t/nn**3)
                for i in range(F):
                    w=co*np.prod([g[j] for j in range(F) if j!=i]+[np.ones_like(co)],0); P,p12,A,p45,B,_=st[i]; gr=np.zeros((d,S)); sc=s.sc[t_i]
                    X=(B@w.T).reshape(N,S,S,S)           # contracted B side, indices r1 r2 r3
                    Y=(A@w).reshape(N,S,S,S)
                    for Z,p,q in ((X,P[:3],0),(Y,P[3:],3)):
                        z3=(Z@p[2][:,None,:,None])[...,0]                       # N,S,S
                        gr+=sc[q]@(z3@p[1][:,:,None])[...,0]; gr+=sc[q+1]@(p[0][:,None,:]@z3)[:,0,:]
                        pp=(p[0][:,:,None]*p[1][:,None,:]).reshape(N,1,S*S); gr+=sc[q+2]@(pp@Z.reshape(N,S*S,S))[:,0,:]
                    Jb[i][t_i]=pw*(gr.T/t-3*dn[i]/nn).ravel()
            JJ+=Jb
        return r,np.concatenate(JJ,1)
if __name__=="__main__":
    import time
    for d,S in ((6,3),(12,3),(16,3),(20,3),(12,4)):
        a=FS(d); rng=np.random.default_rng(0); lt=a.lt(4)
        for q in range(50):
            bl=[(2,np.ones(S),[(1,rng.normal(size=(S,d))/d**.5),(1,rng.normal(size=(S,d))/d**.5)])]; o=a.FJ(bl,lt)
            if o is not None: break
        t=time.time(); a.FJ(bl,lt); t1=time.time()-t
        if d==6: o2=BS.FJ(a,bl,lt); print("agree",np.abs(o[0]-o2[0]).max(),np.abs(o[1]-o2[1]).max())
        print(d,S,f"{t1:.3f}s",flush=True)
