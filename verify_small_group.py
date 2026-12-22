"""Numerical check of the small-group theorem: tests over F_q, q=p^k, for ALL ratios s in F_q minus {0,-1}.
z = sqrt(1-u)|0> + i sqrt(u) D^(-1/2) sum chi(Tr f(x))|x>,  V=F_q^m, D=q^m.  Needs NumPy."""
import itertools
import numpy as np
assert __debug__

class GF:
    def __init__(s, p, k):
        s.p, s.k, s.q = p, k, p**k
        E = np.array(list(itertools.product(range(p), repeat=k)), dtype=np.int64)   # c0 is most significant digit
        s.E = E; wt = p**np.arange(k-1, -1, -1); s.wt = wt
        for mod in itertools.product(range(p), repeat=k):       # x^k = mod
            def mulx(v):
                r = np.zeros_like(v); r[..., 1:] = v[..., :-1]
                return (r + v[..., -1:]*np.array(mod)) % p
            M = np.zeros((s.q, s.q), dtype=np.int64); acc = np.zeros((s.q, s.q, k), dtype=np.int64); t = E.copy()
            for j in range(k):
                acc += E[:, None, j:j+1]*t[None]; t = mulx(t)
            M = (acc % p)@wt
            if (M[1:, 1:] != 0).all(): break                     # no zero divisors: a field
        s.mul = M; s.add = ((E[:, None]+E[None]) % p)@wt; s.neg = ((-E) % p)@wt
        s.one = int(wt[0]); assert (M[s.one] == np.arange(s.q)).all()
        fr = np.arange(s.q); tr = np.zeros(s.q, dtype=np.int64)
        for _ in range(k):
            tr = s.add[tr, fr]; y = fr.copy()
            for _ in range(p-1): y = s.mul[y, fr]
            fr = y
        s.tr = E[tr, 0]; assert (E[tr, 1:] == 0).all()

def tests(z, K, m):
    q, D = K.q, K.q**m
    X = np.array(list(itertools.product(range(q), repeat=m))); wt = q**np.arange(m-1, -1, -1)
    w = np.exp(2j*np.pi*np.arange(K.p)/K.p); half = K.E[:, :]*((K.p+1)//2) % K.p@K.wt
    def dot(A, B):
        r = np.zeros(np.broadcast_shapes(A.shape, B.shape)[:-1], dtype=np.int64)
        for j in range(m): r = K.add[r, K.mul[A[..., j], B[..., j]]]
        return r
    C = w[K.tr[dot(X[:, None], X[None])]]                       # chi(b.x)
    F = np.empty((D, D), complex)
    for i, a in enumerate(X):
        sh = K.add[X, a]@wt
        F[i] = (C@(z*z[sh].conj()))*w[K.tr[dot(X, half[a])]]
    out = []
    for s in range(1, q):
        t = K.neg[K.add[K.one, s]]
        if t == 0: continue
        i, j = K.mul[s][X]@wt, K.mul[t][X]@wt
        out.append((F*F[np.ix_(i, i)]*F[np.ix_(j, j)]).sum()/D)
    return np.array(out)

def run(p, k, m, name):
    K = GF(p, k); q = K.q; D = q**m
    X = np.array(list(itertools.product(range(q), repeat=m)))
    if m == 1: x = X[:, 0]; f = K.mul[x, K.mul[x, x]]; E, Q = 0, 2*D
    else: x, y = X.T; f = K.mul[K.mul[x, x], y]; E, Q = q, D
    ch = np.exp(2j*np.pi*K.tr[f]/p); assert abs(ch.sum()-E) < 1e-6
    R = lambda u: u**3*Q/D**2+9*u*u*(1-u)/D-6*u*u*(1-u)*E/D**2+3*u*(1-u)**2/D+(1-u)**3
    lo, hi = 0., 1.
    for _ in range(200):
        u = (lo+hi)/2; lo, hi = (u, hi) if R(u) > 3/(D+2) else (lo, u)
    z = 1j*np.sqrt(u/D)*ch; z[0] += np.sqrt(1-u)
    r = tests(z, K, m); e = abs(r-3/(D+2)).max()*(D+2)/3
    assert len(r) == q-2 and e < 1e-10
    v = 1j*np.sqrt(.75/D)*ch; v[0] += .5
    assert abs(tests(v, K, m)-3/(D+2)).max() > 1e-4 or abs(u-.75) < .01   # control: wrong u
    print(f'PASS {name}: q={p}^{k}, m={m}, D={D}, u={u:.10f}, all {q-2} ratios, max relative error {e:.1e}', flush=True)

run(5, 1, 2, 'x^2 y'); run(7, 1, 2, 'x^2 y')
run(5, 3, 1, 'x^3'); run(11, 3, 1, 'x^3')
run(5, 2, 2, 'x^2 y'); run(7, 2, 2, 'x^2 y')
print('All checks passed')
