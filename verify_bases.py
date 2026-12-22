"""Brute-force check of the measurement design: explicit orthonormal bases over F_D, D=p^n, p>=5.
Basis types (chi(t)=exp(2 pi i Tr(t)/p)):
  stabilizer bases (D+1): the computational basis, and { chi(t x^2 + c x)/sqrt(D) }_c for t in F_D
  cubic bases (D+1)D(D-1): U{ chi(a x^3 + b x^2 + c x)/sqrt(D) }_c, a != 0, U = 1 or diag(chi(t x^2)) F
Total weight w=(D-4)/(D^2-4) on the stabilizer bases, 1-w on the cubic bases, uniform inside each.
Frame-potential test: sum w_i w_j |<i|j>|^6 = 6/(D(D+1)(D+2)) iff exact 3-design. No theory is used.
D <= 7: every pair of states. Larger D: one row per class of states equivalent under the listed set's
symmetries, plus several random rows, all of which must agree.  Needs NumPy."""
import sys
import numpy as np
src = open(__file__.replace('verify_bases', 'verify_small_group')).read()
ns = {}; exec(src[:src.index('def tests')], ns); GF = ns['GF']

def run(p, n, full):
    K = GF(p, n); D = K.q; x = np.arange(D); chi = np.exp(2j*np.pi*K.tr/p)
    m, ad = K.mul, K.add; x2 = m[x, x]; x3 = m[x2, x]
    Fo = chi[m]/np.sqrt(D)
    frames = [np.eye(D)]+[chi[m[t, x2]][:, None]*Fo for t in range(D)]
    w = (D-4)/(D*D-4); ns_, nc = D*(D+1), D*D*(D*D-1)
    ws, wc = w/ns_, (1-w)/nc
    def cubic(a): return np.concatenate([(chi[ad[m[a, x3], m[b, x2]]][:, None]*chi[m]).T for b in range(D)])/np.sqrt(D)
    stab = np.concatenate([np.eye(D)]+[(chi[m[t, x2]][:, None]*Fo).T for t in range(D)])
    for k in range(0, len(stab), D): assert np.allclose(stab[k:k+D]@stab[k:k+D].conj().T, np.eye(D))
    C = {a: cubic(a) for a in range(1, D)} if D <= 31 else None
    def row(v, t=6):
        s = ws*(abs(stab.conj()@v)**t).sum()
        for U in frames:
            y = U.conj().T@v
            for a in range(1, D):
                s += wc*(abs((C[a] if C else cubic(a)).conj()@y)**t).sum()
        return s
    tgt = 6/(D*(D+1)*(D+2))
    if full:
        tot = ws*sum(row(v) for v in stab)
        for U in frames:
            for a in range(1, D):
                tot += wc*sum(row(U@v) for v in C[a])
        ctl = None
    else:
        g = next(g for g in range(2, D) if m[1 if n == 1 else K.one, g] == g and len({*orbit(m, g, D)}) == D-1)
        cls = 3 if D % 3 == 1 else 1; reps = [K.one]
        for _ in range(cls-1): reps.append(m[reps[-1], g])
        rng = np.random.default_rng(1)
        rs = [row(v) for v in stab[rng.integers(0, len(stab), 3)]]; assert np.ptp(rs) < 1e-12*max(rs)
        rc = []
        for a in reps:
            v = [cubic(a)[0]]
            if D <= 49: v.append(frames[int(rng.integers(1, D+1))]@cubic(a)[int(rng.integers(D*D))])
            q = [row(y) for y in v]; assert np.ptp(q) < 1e-12*max(q); rc.append(q[0])
        tot = w*rs[0]+(1-w)*np.mean(rc)
    N = ns_+nc
    e = abs(tot-tgt)/tgt; assert e < 1e-11
    print(f'PASS D={p}^{n}={D}: {N//D} bases, {N} states, lower bound {D*D*(D+1)//2}, {"all pairs" if full else "class rows"}, relative error {e:.1e}', flush=True)

def orbit(m, g, D):
    y, out = g, [g]
    for _ in range(D-2): y = m[y, g]; out.append(y)
    return out

run(5, 1, True); run(7, 1, True)
for p, n in ((11, 1), (13, 1), (17, 1), (19, 1), (5, 2), (31, 1)): run(p, n, False)
print('All checks passed')
