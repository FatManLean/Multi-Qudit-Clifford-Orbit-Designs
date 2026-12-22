"""Exact verifier: one Clifford orbit is an exact projective 3-design in squarefree composite dimension d (one qudit).
Standard library only, exact integers.  usage: python3 -B verify_composite.py [witnesses.json] [dmax]"""
import itertools, json, sys
from fractions import Fraction as Fr
from collections import Counter
if not __debug__: raise RuntimeError('run with assertions enabled')
R, RHO = 10**40, 10**20                       # center denominator; box radius RHO/R = 1e-20
PERM = list(itertools.permutations(range(3)))

def factors(d):
    out, k = [], 2
    while d > 1:
        if d % k == 0:
            out.append(k); d //= k
            assert d % k, 'squarefree only'
        else: k += 1
    return out

def local(p):
    """Relations T in F_p^3 x F_p^3 spanning the three-copy commutant (rows A|B)."""
    if p == 2: return [frozenset((A+tuple(A[i] for i in s)) for A in itertools.product(range(2), repeat=3)) for s in PERM]
    S = set()
    for v in [(0, 1, p-1)]+[(1, s, (-1-s) % p) for s in range(p)]:
        rows = []
        for A in itertools.product(range(p), repeat=3):
            for a in range(p):
                B = tuple((x+a*y) % p for x, y in zip(A, v))
                if sum(y*(x+z) for x, y, z in zip(A, v, B)) % p == 0: rows.append(A+B)
        assert len(rows) == p**3
        S.add(frozenset(rows)); S.add(frozenset(r[:3]+(r[4], r[3], r[5]) for r in rows))
    assert len(S) == 2*(p+1)
    return sorted(S, key=sorted)

def classes(ps):
    """One representative per class of tuples (T_p)_p under copy permutations on both sides and A<->B."""
    L = [local(p) for p in ps]; ix = [{T: i for i, T in enumerate(X)} for X in L]
    maps = []
    for s in PERM:
        for t in PERM:
            for f in (0, 1):
                c = [s[i] for i in range(3)]+[3+t[i] for i in range(3)]
                if f: c = c[3:]+c[:3]
                maps.append([[I[frozenset(tuple(r[j] for j in c) for r in T)] for T in X] for X, I in zip(L, ix)])
    seen, reps = set(), []
    for k in itertools.product(*[range(len(X)) for X in L]):
        if k in seen: continue
        seen.update(tuple(m[j][i] for j, i in enumerate(k)) for m in maps); reps.append([L[j][i] for j, i in enumerate(k)])
    return reps

def system(d):
    """list of (monomial Counter, Haar value); the all-permutation diagonal class is the norm."""
    ps = factors(d); out = []
    crt = {tuple(x % p for p in ps): x for x in range(d)}
    fix = lambda T, s: sum(all(r[3+i] == r[s[i]] for i in range(3)) for r in T)
    for Ts in classes(ps):
        h = 0
        for s in PERM:
            m = 1
            for T in Ts: m *= fix(T, s)
            h += m
        c = Counter()
        for rows in itertools.product(*Ts): c[tuple(sorted(crt[t] for t in zip(*rows)))] += 1
        val = Fr(h, d*(d+1)*(d+2))
        if val != 1: out.append((c, val))
    return out

def reduce_system(d):
    """Drop equations that are exact linear combinations of the others and of |z|^6 = 1 (identity checked exactly)."""
    n6 = Counter()
    for a in itertools.combinations_with_replacement(range(d), 3):
        n6[tuple(sorted(a+a))] += len(set(itertools.permutations(a)))
    rows = [(n6, Fr(1))]+system(d); keep = []; piv = []; red = []      # red: reduced rows on the pivot monomials
    for c, val in rows:
        r = {k: Fr(w) for k, w in c.items()}; comb = {}
        for t, (q, pr, pc) in enumerate(red):
            x = r.get(q, 0)
            if x:
                for k, w in pr.items():
                    y = r.get(k, 0)-x*w
                    if y: r[k] = y
                    else: r.pop(k, None)
                for k, w in pc.items(): comb[k] = comb.get(k, 0)+x*w
        if r:
            q = next(iter(r)); x = r[q]; i = len(keep); keep.append((c, val))
            red.append((q, {k: w/x for k, w in r.items()}, {**{k: -w/x for k, w in comb.items()}, i: 1/x}))
        else:
            tot, rhs = Counter(), Fr(0)
            for i, w in comb.items():
                rhs += w*keep[i][1]
                for k, u in keep[i][0].items(): tot[k] += w*u
            assert rhs == val and all(tot[k] == c.get(k, 0) for k in set(tot) | set(c)), 'inconsistent relation'
    assert keep[0][0] is n6
    return keep[1:]

def check(rec):
    d, z, act, C = rec['d'], rec['z'], rec['active'], rec['C']
    sysm = reduce_system(d); m = len(sysm)+1
    assert len(z) == d and len(act) == m == len(set(act)) and len(C) == m
    pos = {j: k for k, j in enumerate(act)}
    F, J, big = [], [], 0
    for c, val in sysm:
        t, g = 0, [0]*m
        for mon, k in c.items():
            for j in set(mon):                           # derivative by the product rule
                if j in pos:
                    q = k*mon.count(j); r = list(mon); r.remove(j)
                    for i in r: q *= z[i]
                    g[pos[j]] += q
            for i in mon: k *= z[i]
            t += k
        F.append(Fr(t, R**6)-val); J.append([Fr(x, R**5) for x in g]); big = max(big, sum(c.values()))
    F.append(Fr(sum(x*x for x in z), R*R)-1); J.append([Fr(2*z[j], R) for j in act])
    rho = Fr(RHO, R); top = Fr(max(map(abs, z)), R)+rho
    C = [[Fr(x, 10**30) for x in row] for row in C]
    move = max(abs(sum(a*b for a, b in zip(row, F))) for row in C)
    defect = max(sum(abs(int(i == k)-sum(C[i][j]*J[j][k] for j in range(m))) for k in range(m)) for i in range(m))
    H = max(30*big*top**4, 2)                            # bounds each row sum of second derivatives
    var = max(sum(map(abs, row)) for row in C)*H*rho
    assert defect+var < Fr(1, 2) and move <= rho/4, (d, float(move/rho), float(defect), float(var))
    return m, float(move/rho), float(defect), float(var)

if __name__ == '__main__':
    data = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'witnesses.json')); dm = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    n = 0
    for rec in data:
        if rec['d'] <= dm:
            r = check(rec); n += 1
            print('PASS d=%d equations=%d move/rho=%.1e defect=%.1e variation=%.1e' % ((rec['d'],)+r), flush=True)
    print('PASS', n, 'dimensions')
