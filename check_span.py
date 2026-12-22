"""Exact check of Lemma 2: the 2(p+1) relations T_v, T_v' span the commutant of U^{x3}.

tr(R_S^T R_T) = |S cap T|, so the Gram matrix is an integer matrix. Its rank over the
rationals is at least its rank modulo a large prime. The commutant has dimension 2p+1:
the orbits of SL_2(p) on pairs (u,v) are the zero pair, p+1 directions and p-1 values of [u,v].
"""
from itertools import product
M = (1 << 61) - 1

def relations(p):
    lines = [(1, y, (-1 - y) % p) for y in range(p)] + [(0, 1, p - 1)]
    out = []
    for v in lines:
        T = set()
        for A in product(range(p), repeat=3):
            for a in range(p):
                B = tuple((x + a * w) % p for x, w in zip(A, v))
                if sum(w * (x + y) for w, x, y in zip(v, A, B)) % p == 0:
                    assert (sum(x * x for x in A) - sum(x * x for x in B)) % p == 0
                    T.add(A + B)
        assert len(T) == p ** 3
        out += [T, {t[:3] + (t[4], t[3], t[5]) for t in T}]
    return out

def rank(G):
    G, r = [[x % M for x in row] for row in G], 0
    for c in range(len(G)):
        k = next((i for i in range(r, len(G)) if G[i][c]), None)
        if k is None: continue
        G[r], G[k] = G[k], G[r]
        inv = pow(G[r][c], -1, M)
        for i in range(r + 1, len(G)):
            f = G[i][c] * inv % M
            if f: G[i] = [(x - f * y) % M for x, y in zip(G[i], G[r])]
        r += 1
    return r

for p in (3, 5, 7, 11, 13, 17, 19, 23):
    R = relations(p)
    k = rank([[len(S & T) for T in R] for S in R])
    assert k == 2 * p + 1, (p, k)
    print(f"PASS p={p}: {len(R)} relations, rank {k} = 2p+1", flush=True)
print("PASS all odd primes dividing the 18 dimensions")
