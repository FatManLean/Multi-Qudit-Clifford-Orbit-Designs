"""float solution -> exact record"""
import sys,json,pickle,time,numpy as np,scipy.linalg as sl
from math import log2,ceil
import verify as V
from verify import *
def refine(d,n,bl,reps,log=False):
    m=len(reps); shapes=[(pw,[int(x) for x in c],[np.array(a) for _,a in fac]) for pw,c,fac in bl]
    # rho from the verifier's own H formula, in floats
    H=0; 
    def mk(Y,bits): return dict(d=d,n=n,bits=bits,blocks=[dict(power=pw,signs=c,factors=[[[str(x) for x in v] for v in a] for a in f]) for pw,c,f in Y])
    b0=60; Y=[(pw,c,[[[int(round(float(x)*2**52))<<(b0-52) for x in v] for v in a] for a in fac]) for pw,c,fac in shapes]
    def jac(Y,bits):
        _,val,res=V.data(mk(Y,bits),reps,True); J=np.array([[float(Q(pw*(g*nn-3*h*t[T][0])*2**bits,t[T][0]*nn)) for pw,fac,t,(nn,dn) in val for g,h in zip(t[T][1],dn)] for T in range(m)])
        for T in range(m):
            pass
        return val,res,J
    val,res,J=jac(Y,b0); _,_,piv=sl.qr(J,pivoting=True); act=sorted(int(x) for x in piv[:m]); Ci=np.linalg.inv(J[:,act]); nC=np.abs(Ci).sum(1).max()
    for T in range(m):
        h=0
        for pw,fac,t,(nn,_) in val:
            F=len(fac);S=len(fac[0]);u=max(abs(x) for a in fac for v in a for x in v)/2**b0;M=S**6*(d**3*u**6)**F;a=6*F;N=S*S*(d*u*u)**F;e=2*F
            tl=float(Q(t[T][0],2**(b0*a)));nl=float(Q(nn,2**(b0*e))); h+=pw*(a*a*M/(u*u*tl)+(a*M/(u*tl))**2+3*e*e*N/(u*u*nl)+3*(e*N/(u*nl))**2)
        H=max(H,h)
    rb=ceil(log2(nC*H))+6; bits=rb+ceil(log2(nC*max(1,np.abs(J).sum(1).max())))+6
    Y=[(pw,c,[[[x<<(bits-b0) if bits>=b0 else x>>(b0-bits) for x in v] for v in a] for a in f]) for pw,c,f in Y]
    CB=50; C=[[int(round(x*2**CB)) for x in r] for r in Ci]; idx=[(j,f,s,y) for j,(pw,c,fac) in enumerate(Y) for f in range(len(fac)) for s in range(len(c)) for y in range(d)]
    for it in range(40):
        _,_,res=V.data(mk(Y,bits),reps,False)
        if Q(nC)*2*max(abs(x) for x in res)<=Q(1,2**(rb+3)): break
        for i,a in enumerate(act):
            st=sum(C[i][k]*res[k] for k in range(m))/2**CB; j,f,s,y=idx[a]; Y[j][2][f][s][y]-=round(st*2**bits)
    r=mk(Y,bits); r.update(rho_bits=rb,active=act,C_bits=CB,C=[[str(x) for x in q] for q in C])
    return r
if __name__=="__main__":
    ds=eval(sys.argv[1]); out=[]
    for d in ds:
        t0=time.time(); reps=representatives(d); print("d",d,"tests",len(reps),f"{time.time()-t0:.1f}s",flush=True)
        sol=pickle.load(open(f"../new/c_{d}.pkl",'rb'))
        for n in sorted(sol):
            t0=time.time(); r=refine(d,n,sol[n],reps); t1=time.time(); ok=check(r,reps); print("   bits",r['bits'],"rho",r['rho_bits'],f"refine {t1-t0:.1f}s check {time.time()-t1:.1f}s",flush=True)
            if ok: out.append(r); json.dump(out,open(sys.argv[2],'w'))
