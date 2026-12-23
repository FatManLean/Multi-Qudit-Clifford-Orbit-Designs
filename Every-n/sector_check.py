"""Dimension facts used for R' = min(2D, q^{2n}-1) when d = 2q, n >= 2, q >= 5:
 charge 2:  Sym^2(A (x) B) = Sym^2A (x) Sym^2B + Wedge^2A (x) Wedge^2B, smallest piece >= D
 charge 3:  S_lambda A (x) (piece of S_lambda B) with dim S_lambda A >= 2^n and Heisenberg bound q^n on B
 charge 0:  order-q sector q^{2n}-1 >= 2D"""
from math import comb
def ok(n,q):
    DA,DB=2**n,q**n; D=DA*DB
    c2=min(DA*(DA+1)//2*DB*(DB+1)//2, DA*(DA-1)//2*DB*(DB-1)//2)
    sA=[x for x in (comb(DA+2,3), DA*(DA*DA-1)//3, comb(DA,3)) if x>0]
    return c2>=D and min(sA)>=DA and q**(2*n)-1>=2*D
print(all(ok(n,q) for n in range(2,40) for q in (5,7,11,13,101,10007)))
