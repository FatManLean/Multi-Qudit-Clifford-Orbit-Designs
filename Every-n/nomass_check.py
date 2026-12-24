"""Numerical check of Lemma 13 at d = 6, n = 1 (C^6 = C^2 (x) C^3).  Invariant operators on three copies, compressed to the
symmetric cube, are split into the span of the U(2) x U(3)-invariant ones and its orthogonal complement.  For each, measure the
part of the (ket 1, bra 1) flattening in the order-2 sector  span{P (x) 1 : P = X, Y, Z}."""
import itertools, numpy as np
import verify as V
d=6; a,b=2,3; PERM=list(itertools.permutations(range(3)))
def P(p,dim):
    M=np.zeros((dim**3,dim**3))
    for x in itertools.product(range(dim),repeat=3):
        y=[0]*3
        for i in range(3): y[p[i]]=x[i]
        M[np.ravel_multi_index(y,(dim,)*3),np.ravel_multi_index(x,(dim,)*3)]=1
    return M
Pi=sum(P(p,d) for p in PERM)/6
# CRT basis change C^6 -> C^2 (x) C^3 on each copy
C1=np.zeros((6,6))
for x in range(6): C1[3*(x%2)+x%3,x]=1
C3=np.kron(np.kron(C1,C1),C1)
def op(T):
    r=np.zeros((216,216))
    for w in T:
        for x in range(d):
            u=[(v+x)%d for v in w]; r[np.ravel_multi_index(u[3:],(d,)*3),np.ravel_multi_index(u[:3],(d,)*3)]=1
    return C3@(Pi@r@Pi)@C3.T
tests=[op(T) for T in V.family(d)]
# U(2) x U(3)-invariant operators: pi_A (x) sigma_B in the CRT basis
def split(p,q):
    """pi on the A factors and q on the B factors of (AB)^{(x)3}"""
    M=np.zeros((216,216))
    for x in itertools.product(range(2),repeat=3):
        for y in itertools.product(range(3),repeat=3):
            xx=[0]*3; yy=[0]*3
            for i in range(3): xx[p[i]]=x[i]; yy[q[i]]=y[i]
            M[np.ravel_multi_index([3*xx[i]+yy[i] for i in range(3)],(6,)*3),np.ravel_multi_index([3*x[i]+y[i] for i in range(3)],(6,)*3)]=1
    return M
Pc=C3@Pi@C3.T
U=[Pc@split(p,q)@Pc for p in PERM for q in PERM]
Ub=np.array([u.ravel() for u in U]); Q,s,_=np.linalg.svd(Ub.T,full_matrices=False); Q=Q[:,s>1e-9*s[0]]
pauli=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.array([[1,0],[0,-1]])]
def order2(Y):
    Y=Y.reshape(6,36,6,36); tot=0
    for Pm in pauli:
        Z=np.kron(Pm,np.eye(3)); c=np.einsum('ij,jaib->ab',Z.conj().T,Y); tot+=np.linalg.norm(c)**2
    return np.sqrt(tot)
comp=[];inv=[]
for Y in tests:
    y=Y.ravel(); yu=Q@(Q.T.conj()@y); yc=y-yu
    inv.append(order2(yu.reshape(216,216))/max(np.linalg.norm(y),1e-30)); comp.append(order2(yc.reshape(216,216))/max(np.linalg.norm(y),1e-30))
print(f"U(2)xU(3)-invariant span has dimension {Q.shape[1]}")
print(f"order-2 sector weight: invariant parts up to {max(inv):.2e}; orthogonal complements up to {max(comp):.1e}")
