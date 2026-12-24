#!/usr/bin/env python3
"""Checks for the qutrit section of Design-Strength.pdf (NumPy).   python3 -B qutrit_check.py      (about a minute)
For n = 1..6 qutrits (field F_{3^n}): the formulas for S_3, S_4 along z_u, for S_3 along w_u, and the inequalities used for the closed curve."""
import numpy as np, itertools
IRR={1:[0],2:[2,2],3:[1,2,0],4:[2,1,0,0],5:[1,2,0,0,0],6:[2,1,0,0,0,0]}   # x^n + c_{n-1} x^{n-1} + ... + c_0, listed from c_0
def setup(n):
    c=IRR[n]; M=np.zeros((n,n),int)
    for i in range(n-1): M[i+1,i]=1
    M[:,n-1]=[-x for x in c]
    P=[np.eye(n,dtype=int)]
    for _ in range(n-1): P.append(P[-1]@M)
    P=np.array(P); X=np.array(list(itertools.product(range(3),repeat=n))); mats=np.tensordot(X,P,1)
    for m in mats[1:]: assert round(np.linalg.det(m))%3!=0                                # F_3[theta] is a field
    cube=np.array([np.trace(m@m@m)%9 for m in mats])                                    # Tr(x^3) in the Galois ring Z_9[theta], x lifted by digits
    G=np.array([[np.trace(P[i]@P[j])%3 for j in range(n)] for i in range(n)])
    return X,np.exp(2j*np.pi*cube/9)/np.sqrt(3**n),G
def S(z,X,G):
    n=X.shape[1]; D=3**n; w=np.exp(2j*np.pi/3); idx=lambda Y:(Y%3)@(3**np.arange(n)[::-1]); B=X@G@X.T%3; E=w**B; out=np.empty((D,D),complex)
    for i,a in enumerate(X): out[i]=(z.conj()[idx(X+a)]*z)@E*w**(2*B[i]%3)                  # <z|W_ab|z>, W_ab|x> = w^Tr(bx+ab/2)|x+a>
    return (out**3).sum(),(abs(out)**4).sum()
if __name__=='__main__':
    us=np.linspace(0,1,20001); d=1-us
    f=2*us**3+3*us**2*d+13.5*us*d*d; i=np.argmax(f); u0=(48-279**.5)/75
    print(f"max of 2u^3+3u^2(1-u)+13.5u(1-u)^2 = {f[i]:.5f} at u = {us[i]:.4f} (closed form {u0:.4f}, value {2*u0**3+3*u0**2*(1-u0)+13.5*u0*(1-u0)**2:.5f})"); assert f.max()<2.3631
    g=(1-us)**2*(1+6*us); assert g.max()<343/243+1e-12
    for n in range(1,7):
        X,c,G=setup(n); D=3**n; h=3*D/(D+2); e0=np.zeros(D,complex); e0[0]=1; err=0
        for u in (.15,.4,.65,.9,1.):
            s3,s4=S(np.sqrt(1-u)*e0+1j*np.sqrt(u)*c,X,G); de=1-u
            f3=1+u**3+6*u*u*de+(D-1)*de**3; f4=1+(D-1)*de**4+(1-1/D)*(u**4+8*u**3*de+6*u*u*de*de)+4*u**3*de/D
            err=max(err,abs(s3-f3),abs(s4-f4),abs((f3-f4)-(u*de*((D-1)*de**2-u**2)+u*u/D*(u*u+4*u*de+6*de*de))))
        e=1 if n==1 else 3**(n-1)                                                           # index of the field element 1 and of -1
        Xl=[tuple(x) for x in X]; i1=Xl.index(tuple([1]+[0]*(n-1))); im=Xl.index(tuple([2]+[0]*(n-1)))
        chi=np.zeros(D,complex); chi[i1]=2**-.5; chi[im]=-2**-.5
        B=X@G@X.T%3; gam=sum(np.exp(2j*np.pi*B[i,i]/3) for i in range(D)); ep=np.exp(2j*np.pi*n/9); eta=1 if n%2==0 else -1
        mu=(-4.5*gam/D*(ep**-5+eta*ep**5)); assert abs(mu.imag)<1e-9 and abs(mu)<=9/np.sqrt(D)+1e-9; mu=mu.real
        for u in (0,.2,.45,.7,.9,1.):
            de=1-u; s3,_=S(np.sqrt(de)*chi+np.sqrt(u)*c,X,G); err=max(err,abs(s3-(2*u**3+u*u*de*(3+mu)+u*de*de*(9+4.5*np.cos(4*np.pi*n/9)))))
        # last arc: states on F_3 have S4 >= D/2
        mn=min(S(np.cos(p)*e0+np.sin(p)*chi,X,G)[1].real for p in np.linspace(0,np.pi/2,9))
        print(f"n={n} D={D}: formula error {err:.1e}; mu={mu:+.4f}; min S4 on the last arc {mn:.3f} (D/2 = {D/2}); h = {h:.4f}",flush=True)
        assert err<1e-9 and mn>=D/2-1e-9
    print("all checks passed")
