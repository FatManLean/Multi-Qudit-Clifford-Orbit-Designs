import sys, json, numpy as np, scipy.linalg as sl, time
from fractions import Fraction as Fr
from verify_composite import *
def solve(d):
    S = reduce_system(d); K = [np.array(list(c.keys())) for c, _ in S]; W = [np.array(list(c.values()), float) for c, _ in S]
    v = np.array([float(x) for _, x in S]); m = len(S)+1; rng = np.random.default_rng(d)
    def FJ(z):
        F = np.zeros(m); J = np.zeros((m, d))
        for i, (k, w) in enumerate(zip(K, W)):
            y = z[k]; P = w*y.prod(1); F[i] = P.sum()-v[i]
            J[i] = np.bincount(k.ravel(), (P[:, None]/y).ravel(), d)
        F[-1] = z@z-1; J[-1] = 2*z; return F, J
    for tr in range(60):
        z = rng.normal(size=d); z /= np.linalg.norm(z); mu = 1e-3; F, J = FJ(z)
        for it in range(300):
            s = J.T@np.linalg.solve(J@J.T+mu*np.eye(m)*np.trace(J@J.T)/m, F); a, B = FJ(z-s)
            if np.linalg.norm(a) < np.linalg.norm(F): z = z-s; F, J = a, B; mu = max(mu/5, 1e-16)
            else: mu = max(mu*4, 1e-14)
            if abs(F).max() < 1e-14 or mu > 1e6: break
        if abs(F).max() < 1e-12 and np.linalg.svd(J)[1][-1] > 1e-4: break
    else: return None, m
    act = sorted(sl.qr(J, pivoting=True)[2][:m].tolist()); Ci = np.linalg.inv(J[:, act])
    Z = [int(round(x*10**17))*10**23 for x in z]
    for _ in range(3):                                     # exact residual, float inverse
        f = []
        for c, val in S:
            t = 0
            for mon, k in c.items():
                for i in mon: k *= Z[i]
                t += k
            f.append(Fr(t, R**6)-val)
        f.append(Fr(sum(x*x for x in Z), R*R)-1); q = max(abs(x) for x in f)
        if q < Fr(1, 10**32): break
        step = Ci@np.array([float(x/q) for x in f])
        for j, s in zip(act, step): Z[j] -= int(Fr(float(s))*q*R)
    return dict(d=d, z=Z, active=act, C=[[int(x*10**30) for x in r] for r in Ci]), m
if __name__ == '__main__':
    ds = [d for d in range(int(sys.argv[1]), int(sys.argv[2])+1) if all(d % (k*k) for k in range(2, d)) and any(d % k == 0 for k in range(2, d))]
    out = []
    for d in ds:
        t = time.time(); r, m = solve(d)
        if r is None: print(d, 'equations', m, 'NOT FOUND', flush=True); continue
        out.append(r); print(d, 'equations', m, 'ok', check(r)[1:], '%.0fs' % (time.time()-t), flush=True); json.dump(out, open(sys.argv[3], 'w'))
