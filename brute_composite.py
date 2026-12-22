"""Independent check: average |<z|U|z>|^6 over the WHOLE projective Clifford group of Z_d (d^2 * |SL2(Z_d)| elements).
Uses none of the relations in verify_composite.py. Needs NumPy."""
import json, sys, numpy as np
def run(z, d):
    x = np.arange(d); F = np.exp(2j*np.pi*np.outer(x, x)/d)/np.sqrt(d)
    P = np.exp(2j*np.pi*x*x*((d+1)//2)/d) if d % 2 else np.exp(1j*np.pi*x*x/d)
    # label action on (shift, clock): Fourier (a,b)->(-b,a), phase (a,b)->(a,a+b); verified below
    X = np.roll(np.eye(d), 1, 0); Z = np.diag(np.exp(2j*np.pi*x/d))
    par = lambda A, B: abs(abs(np.trace(A.conj().T@B))-d) < 1e-8
    Pm = np.diag(P); T = Pm@X@Pm.conj().T
    assert par(F@X@F.conj().T, Z) and par(F@Z@F.conj().T, X.T) and par(T, X@Z)
    gens = [(lambda M: (-M[2] % d, -M[3] % d, M[0], M[1]), lambda V: V@F.T), (lambda M: (M[0], M[1], (M[2]+M[0]) % d, (M[3]+M[1]) % d), lambda V: V*P)]
    seen = {(1, 0, 0, 1)}; fr = [(1, 0, 0, 1)]; V = z[None].astype(complex); tot = 0.; n = 0; sh = (x[:, None]+x[None]) % d; zc = z.conj()[sh]
    while fr:
        for k in range(0, len(fr), 500):
            tot += (abs(np.fft.fft(zc[None]*V[k:k+500, None, :], axis=2))**6).sum()
        n += len(fr); nf, nv = [], []
        for g, act in gens:
            W = act(V); idx = []
            for i, M in enumerate(fr):
                Q = g(M)
                if Q not in seen: seen.add(Q); nf.append(Q); idx.append(i)
            nv.append(W[idx])
        fr = nf; V = np.concatenate(nv) if nf else V
    order = d**3
    for p in range(2, d+1):
        if d % p == 0 and all(p % k for k in range(2, p)): order = order//(p*p)*(p*p-1)
    assert n == order
    return tot/(n*d*d)*d*(d+1)*(d+2)/6-1, n*d*d
if __name__ == '__main__':
    for r in json.load(open(sys.argv[1])):
        d = r['d']
        if d > int(sys.argv[2]): continue
        z = np.array([a/10**40 for a in r['z']]); z /= np.linalg.norm(z); e, N = run(z, d)
        q = np.random.default_rng(0).normal(size=d); q /= np.linalg.norm(q); c, _ = run(q, d)
        assert abs(e) < 1e-11 and abs(c) > 1e-6
        print(f'PASS d={d}: {N} Clifford elements, relative error {abs(e):.1e} (random state: {abs(c):.1e})', flush=True)
