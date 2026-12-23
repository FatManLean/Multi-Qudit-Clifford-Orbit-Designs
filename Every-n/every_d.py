#!/usr/bin/env python3
"""Every composite d at once (Theorem 11 of Every-n.pdf).  Python standard library only.

Checks in exact rational arithmetic that E(d,n) < 1 whenever R(d,n) >= K (B(d)-1)^2, with K = 330^2,
where B(d) is the number of tests, R(d,n) = p^(2n) - 1 (p the least prime factor; 9^n - 3^n for d = 9).
Then prints the resulting threshold N(d) for the dimensions given on the command line.
    python3 -B every_d.py 4 6 12 1024 2310"""
import sys
from fractions import Fraction as Q
from threshold import VAR, MEAN, root, R, B
K=330**2
b=[Q(0)]*7; mu=[Q(0)]*7
for l,v in VAR.items(): b[len(l)-1]+=v
for l,v in MEAN.items(): mu[len(l)-1]+=v
x=Q(1,330)                      # x = M / sqrt(R) <= 1/330 under the hypothesis
Ebar=Q(1,2)+sum(root(b[k])*2**(k-1)*x**k for k in range(1,7))+sum(root(mu[k])*2**(k-1)*x**(k-1) for k in range(2,7))+Q(4,K)
assert Ebar<1
def least_prime(d): return next(p for p in range(2,d+1) if d%p==0)
def N(d):
    """least n >= 2 with R(d,n) >= K (B(d)-1)^2"""
    n=2
    while R(d,n)<K*(B(d)-1)**2: n+=1
    return n
if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions must be enabled')
    print(f"K = {K}; bound on E at the threshold: {float(Ebar):.4f} < 1")
    for d in map(int,sys.argv[1:]):
        p=least_prime(d); assert p<d, f"{d} is prime"
        print(f"d={d} p={p} B(d)={B(d)} N(d)={N(d)}",flush=True)
