import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
"""Lemma 7 of Prime-Powers.pdf: numbers of tests in T_s and of those fixed by S2 x S2, for prime powers, against the closed form g(p,k,i).
   python3 -B traces.py      (a few minutes)"""
import sys, functools, json
from math import gcd
from verify import family, shifted, B
def g(p,k,i): return sum(p**b*(1+(p+1)*((p**(i-b)-1)//(p-1))+(k-i)*p**(i-b)) for b in range(i+1))
def tr(p,k):
    d=p**k; fam=family(d); out={}
    third={T:functools.reduce(gcd,[w[5] for w in T],d) for T in fam}
    mv=lambda T,a,b: shifted(d,[((w[1],w[0],w[2]) if a else w[:3])+((w[4],w[3],w[5]) if b else w[3:]) for w in T])
    fx={T:(1,int(mv(T,0,1)==T),int(mv(T,1,0)==T),int(mv(T,1,1)==T)) for T in fam}
    for i in range(k+1):
        S=[T for T in fam if (d//third[T])<=p**i]; out[i]=tuple(sum(fx[T][j] for T in S) for j in range(4)); assert out[i][0]==g(p,k,i),(out[i],g(p,k,i))
    return out
if __name__=='__main__':
    for p,k in ((2,1),(2,2),(2,3),(2,4),(2,5),(3,1),(3,2),(3,3),(5,1),(5,2),(7,1),(7,2)): print(p,k,tr(p,k),flush=True)
