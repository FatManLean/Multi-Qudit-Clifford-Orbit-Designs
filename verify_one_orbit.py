"""Checks for "One Clifford orbit suffices for two or more qudits".

Needs Python 3.10+ and NumPy. No input files, no network. Leave assertions enabled.

Part 1  EXACT. For every ratio s and every pattern (I,J) of zero entries, the character sum
        N_{I,J}(s) of Section 3 is computed as an integer histogram over F_p and compared with the
        value used in the proof. No floating point is involved.
Part 2  EXACT. For trace cubics over F_{p^3}, p = 1 mod 3: the moments sum S(c) and sum S(c)^2, that some
        class has S(c)^2 <= 2p^3, and Q = S(c)^2.
Part 3  NUMERICAL. All p-2 line tests R_s of the actual state at the root u, from its Weyl function.
Part 4  NUMERICAL. All 2(p+1) stochastic Lagrangian tests (non-graphs included), by a separate route.
Part 5  CONTROLS. A cubic violating hypothesis (H), and a wrong u, must fail.
These checks support the proof. The theorem for all p and n rests on the written argument.
"""
import itertools
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Run with assertions enabled')
PAT = [(I, J) for a in range(4) for b in range(4)
       for I in itertools.combinations(range(3), a) for J in itertools.combinations(range(3), b)]


def is_prime(n):
    return n > 1 and all(n % k for k in range(2, int(n**.5)+1))


def noncube(p):
    return next(g for g in range(2, p) if pow(g, (p-1)//3, p) != 1)


# ---------- cubic forms: each takes an integer array (..., n) and returns values mod p ----------
def pairs(p, n):
    """x1^2 x2 + x3^2 x4 + ...  (n even)"""
    return lambda X: sum(X[..., 2*i]**2 % p*X[..., 2*i+1] for i in range(n//2)) % p


def cube_plus_pairs(p, n):
    """x1^3 + x2^2 x3 + x4^2 x5 + ...  (n odd, p = 2 mod 3)"""
    return lambda X: (X[..., 0]**3 + sum(X[..., 2*i+1]**2 % p*X[..., 2*i+2] for i in range(n//2))) % p


def trace_cubic(p, j):
    """Tr(theta^j x^3)/3 on F_p[theta]/(theta^3-g), g a noncube (p = 1 mod 3, n = 3)."""
    g = noncube(p)

    def f(X):
        a, b, c = X[..., 0], X[..., 1], X[..., 2]
        if j == 0:
            return (a**3 + g*b**3 + g*g*c**3 + 6*g*a*b*c) % p
        if j == 1:
            return g*((3*(a*a*c + a*b*b) + 3*g*b*c*c) % p) % p
        return g*((3*a*a*b + 3*g*(b*b*c + a*c*c)) % p) % p
    return f


def grid(p, n):
    return np.array(list(itertools.product(range(p), repeat=n)), dtype=np.int64)


def charsum(h):
    """Exact value of sum_t h[t] zeta^t if it is an integer, else None."""
    h = [int(v) for v in h]
    return h[0]-h[1] if len(set(h[1:])) == 1 else None


# ---------- Part 1 ----------
def solve_line_system(p, rows):
    """Basis of the solutions (h,a,b) in F_p^3 of the given linear forms."""
    M = [list(r) for r in rows]
    piv, r = [], 0
    for c in range(3):
        k = next((i for i in range(r, len(M)) if M[i][c] % p), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [v*inv % p for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] % p:
                t = M[i][c]
                M[i] = [(x-t*y) % p for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    out = []
    for c in range(3):
        if c not in piv:
            v = [0, 0, 0]
            v[c] = 1
            for i, q in enumerate(piv):
                v[q] = -M[i][c] % p
            out.append(v)
    return out


def exact_counts(p, n, f, name, expect_equal=True):
    V = grid(p, n)
    D = p**n
    inv2 = (p+1)//2
    table = {}
    iso = 0
    for s in range(1, p-1):
        v = (1, s, (-1-s) % p)
        w = ((v[1]-v[2]) % p, (v[2]-v[0]) % p, (v[0]-v[1]) % p)
        A = [(1, -v[i]*inv2 % p, w[i]) for i in range(3)]           # coefficients of (h,a,b)
        B = [(1, v[i]*inv2 % p, w[i]) for i in range(3)]
        isotropic = (1+s+s*s) % p == 0
        iso += isotropic
        for I, J in PAT:
            basis = solve_line_system(p, [A[i] for i in I]+[B[j] for j in J])
            k = len(basis)
            hist = np.zeros(p, dtype=np.int64)
            # the k free vectors run over V^k; the first is looped, the rest are vectorized
            def add(vecs):                      # vecs: list of k arrays (...,n)
                tot = 0
                for sign, rows in ((1, A), (-1, B)):
                    for r in rows:
                        c = [sum(r[t]*basis[m][t] for t in range(3)) % p for m in range(k)]
                        tot = tot + sign*f(sum(ci*x for ci, x in zip(c, vecs)) % p)
                np.add(hist, np.bincount((tot % p).ravel(), minlength=p), out=hist)
            if k == 0:
                hist[0] = 1
            elif k == 1:
                add([V])
            elif k == 2:
                for x in V:
                    add([np.broadcast_to(x, V.shape), V])
            else:                               # the common shift h drops out of the phase (Lemma 4)
                assert basis == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                for x in V:
                    add([np.zeros_like(V), np.broadcast_to(x, V.shape), V])
                rng = np.random.default_rng(s)
                h, a, b = (V[rng.integers(0, D, 4000)] for _ in range(3))
                q = lambda h: sum(f((r[0]*h+r[1]*a+r[2]*b) % p)*sg for sg, R in ((1, A), (-1, B)) for r in R) % p
                assert np.array_equal(q(h), q(0*h))
                hist *= D
            table.setdefault((len(I), len(J)), set()).add((charsum(hist), isotropic and {len(I), len(J)} == {0, 3}))
    E = charsum(np.bincount(f(V), minlength=p))
    ok = all(len({c for c, i in vals if not i}) == 1 and None not in {c for c, i in vals} for vals in table.values())
    if not expect_equal:
        assert not ok
        print(f'  control {name}, p={p}: tests differ between ratios, as they must')
        return
    assert ok and E is not None
    Q = next(iter(table[0, 0]))[0]//D
    want = {(0, 0): D*Q, (1, 0): Q, (0, 1): Q, (1, 1): D, (2, 0): E, (0, 2): E, (3, 0): 1, (0, 3): 1}
    for key, vals in table.items():
        assert {c for c, i in vals if not i} == {want.get(key, 1)}, (key, vals)
        assert {c for c, i in vals if i} <= {E}
    assert Q*(D+2) < 3*D*D
    print(f'  PASS {name}, p={p}, n={n}: all {p-2} ratios, {len(PAT)} zero patterns, isotropic ratios {iso}, E={E}, Q={Q}, D={D}')
    return E, Q


# ---------- the state and its polynomial ----------
def R_poly(D, E, Q):
    return lambda u: u**3*Q/D**2 + 9*u*u*(1-u)/D - 6*u*u*(1-u)*E/D**2 + 3*u*(1-u)**2/D + (1-u)**3


def root(D, E, Q):
    g, lo, hi = R_poly(D, E, Q), 0.0, 1.0
    for _ in range(200):
        m = (lo+hi)/2
        lo, hi = (m, hi) if g(m) > 3/(D+2) else (lo, m)
    return (lo+hi)/2


def state(p, n, f, u):
    D = p**n
    z = 1j*np.sqrt(u/D)*np.exp(2j*np.pi*f(grid(p, n))/p)
    z[0] += np.sqrt(1-u)
    return z


def index(X, p):
    r = np.zeros(X.shape[:-1], dtype=np.int64)
    for k in range(X.shape[-1]):
        r = r*p+X[..., k]
    return r


def line_tests(z, p, n):
    G = grid(p, n)
    D = len(z)
    w = np.exp(2j*np.pi*np.arange(p)/p)
    F = np.empty((D, D), complex)
    for i, a in enumerate(G):
        F[i] = np.fft.ifftn((z*np.conj(z[index((G+a) % p, p)])).reshape((p,)*n)).ravel()*D*w[(G@a*((p+1)//2)) % p]
    out = []
    for s in range(1, p-1):
        i, j = index(s*G % p, p), index((p-1-s)*G % p, p)
        out.append((F*F[np.ix_(i, i)]*F[np.ix_(j, j)]).sum()/D)
    return np.array(out)


def numeric(p, n, f, name, E, Q):
    D = p**n
    u = root(D, E, Q)
    z = state(p, n, f, u)
    assert abs(np.vdot(z, z)-1) < 1e-12
    err = abs(line_tests(z, p, n)-3/(D+2)).max()*(D+2)/3
    assert err < 1e-11
    print(f'  PASS {name}, p={p}, n={n}, D={D}: u={u:.12f}, max relative error over {p-2} tests {err:.1e}')
    return z


# ---------- Part 4: all stochastic Lagrangian subspaces ----------
def subspaces(p):
    R = range(p)
    q = lambda x, y: (sum(a*b for a, b in zip(x[:3], y[:3]))-sum(a*b for a, b in zip(x[3:], y[3:]))) % p

    def line(x):
        t = next((c for c in x if c), 0)
        return tuple(c*pow(t, -1, p) % p for c in x) if t else ()
    L = sorted({line(v) for a, b, c, d in itertools.product(R, repeat=4)
                if any(v := (0, a, b, c, d, (a+b-c-d) % p)) and not q(v, v)})
    seen = {}
    for x, y in itertools.combinations(L, 2):
        if q(x, y) == 0:
            key = frozenset([y]+[line(tuple((i+t*j) % p for i, j in zip(x, y))) for t in R])
            if key not in seen:
                seen[key] = np.array([[(i+j*c+k*d) % p for c, d in zip(x, y)] for i, j, k in itertools.product(R, repeat=3)])
    assert len(seen) == 2*(p+1)
    return list(seen.values())


def all_subspace_tests(p, z):
    vals = []
    for T in subspaces(p):
        a, b = np.divmod(np.arange(len(T)**2), len(T))
        lab = T[a]*p+T[b]                                        # two sites
        vals.append(np.prod(np.conj(z[lab[:, :3]])*z[lab[:, 3:]], axis=1).sum())
    vals = np.array(vals)
    D = len(z)
    perm = abs(vals-1) < 1e-9
    assert perm.sum() == 6
    err = abs(vals[~perm]-3/(D+2)).max()*(D+2)/3
    assert err < 1e-10
    print(f'  PASS p={p}, n=2: {len(vals)} subspaces, 6 permutations equal 1, other {len(vals)-6} match, max relative error {err:.1e}')


def main():
    print('Part 1. Exact character sums')
    res = {}
    for p in (5, 7, 11, 13):
        res[p, 2] = exact_counts(p, 2, pairs(p, 2), 'x1^2 x2')
    res[5, 3] = exact_counts(5, 3, cube_plus_pairs(5, 3), 'x1^3 + x2^2 x3')
    j7 = min(range(3), key=lambda j: charsum(np.bincount(trace_cubic(7, j)(grid(7, 3)), minlength=7))**2)
    res[7, 3] = exact_counts(7, 3, trace_cubic(7, j7), f'trace cubic, class {j7}')
    print('Part 2. Trace cubics over the cubic extension, exact')
    best = {}
    for p in (7, 13, 19, 31, 37, 43):
        V = grid(p, 3)
        S = [charsum(np.bincount(trace_cubic(p, j)(V), minlength=p)) for j in range(3)]
        assert None not in S and sum(S) == 0 and sum(x*x for x in S) == 6*p**3 and min(x*x for x in S) <= 2*p**3
        best[p] = min(range(3), key=lambda j: S[j]**2)
        print(f'  PASS p={p}: S = {S}, sum 0, sum of squares 6p^3, smallest square / p^3 = {min(x*x for x in S)/p**3:.4f}')
    print('Part 3. The state at its root, all line tests')
    keep = {}
    for p in (5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        z = numeric(p, 2, pairs(p, 2), 'x1^2 x2', p, p*p)
        keep[p] = z
    for p in (5, 11):
        numeric(p, 3, cube_plus_pairs(p, 3), 'x1^3 + x2^2 x3', 0, 2*p**3)
    for p in (7, 13):
        f = trace_cubic(p, best[p])
        E = charsum(np.bincount(f(grid(p, 3)), minlength=p))
        numeric(p, 3, f, f'trace cubic, class {best[p]}', E, E*E)
    for p in (5, 7):
        numeric(p, 4, pairs(p, 4), 'x1^2 x2 + x3^2 x4', p*p, p**4)
    numeric(5, 5, cube_plus_pairs(5, 5), 'x1^3 + x2^2 x3 + x4^2 x5', 0, 2*5**5)
    print('Part 4. Every stochastic Lagrangian test')
    for p in (5, 7, 11):
        all_subspace_tests(p, keep[p])
    print('Part 5. Controls')
    exact_counts(7, 2, lambda X: (X[..., 0]**3+X[..., 1]**3) % 7, 'x1^3 + x2^3', expect_equal=False)
    z = state(7, 2, pairs(7, 2), 0.75)
    assert abs(line_tests(z, 7, 2)-3/51).max() > 1e-3
    print('  control wrong u at p=7: tests agree with each other but miss the target, as they must')
    print('All checks passed')


if __name__ == '__main__':
    main()
