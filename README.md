# One Clifford orbit suffices for two or more qudits

**Research draft, 21 December 2026.** [Read the proof (6 pages)](One-Orbit.pdf) · [LaTeX source](One-Orbit.tex) · [Verification log](verification.txt)

Project directed by FatManLean. Claude (Anthropic) found and wrote the argument and the code. ChatGPT (OpenAI) contributed the sampling correction and exposition in Addendum 2. Independent mathematical review is pending. No priority is claimed.

## Result

For every prime p ≥ 5 and every n ≥ 2, one explicit pure state of n qudits has a Clifford orbit that is an exact complex projective 3-design with equal weights.

For two qudits the state is

    sqrt(1-u) |0,0>  +  i sqrt(u) p^(-1) Σ exp(2πi x²y/p) |x,y>

with one real u in (0,1), a root of a cubic equation: u = 0.645548676 at p = 5 and u = 0.713219610 at p = 7.

| Local prime p | Number of qudits n | One orbit is enough? |
| --- | --- | --- |
| 2, 3 | every n | Yes, already known |
| p ≥ 5 | every n ≥ 2 | **Yes, Theorem 1** |
| p ≡ 2 (mod 3) | n = 1 | Yes, same proof (already in [Single-Clifford-Orbit-3-Designs](https://github.com/FatManLean/Single-Clifford-Orbit-3-Designs)) |
| p ≡ 1 (mod 3) | n = 1 | [Every prime through 5022](https://github.com/FatManLean/Single-Clifford-Orbit-3-Designs), open from 5023 |

**Composite local dimension (new, 24 December 2026).** [Every-n.pdf](Every-n/Every-n.pdf) settles every composite local dimension up to 25 for every number of particles.

| Composite local dimension d | Number of particles n | One orbit is enough? |
| --- | --- | --- |
| every composite d up to 25 | every n | **Yes** |
| every composite d up to 57 | n = 1 | **Yes** |
| every composite d up to 40, and 46, 51 | n = 2 | **Yes** |
| every d = pq, p < q primes | every n ≥ 7; every n ≥ 6 if p ≥ 5, n ≥ 4 if p ≥ 13, n ≥ 3 if p ≥ 79 | **Yes** |
| d = 2q, q prime | also n = 6 when q ≥ 59 and n = 5 when q ≥ 3511 | **Yes** |
| every composite d | n ≥ N(d), an explicit threshold: 5 for d = p² with p ≥ 11, 13 for d = 4 | **Yes** |
| every composite d ≤ 100 | n ≥ 12 or less ([Prime-Powers](#prime-power-local-dimensions)) | **Yes** |
| d = p^k, every prime p, 2 ≤ k ≤ 9 | n ≥ 13 ([Prime-Powers](#prime-power-local-dimensions)) | **Yes** |
| other composite d | n ≥ 28 | Yes, by [cyclic-clifford-orbits](https://github.com/FatManLean/cyclic-clifford-orbits) |

Together with the prime case, one orbit is enough for **every n in every local dimension up to 25**. The first open cases are d = 26 with n = 3 to 6. Whether one orbit is enough for every d is open.

For prime local dimension this improves the [four-orbit bound](https://github.com/FatManLean/four-clifford-orbits) to one orbit for n ≥ 2, and the threshold n ≥ 28 in [cyclic-clifford-orbits](https://github.com/FatManLean/cyclic-clifford-orbits) to n ≥ 2. Theorem 1 itself covers prime local dimension only.

## The idea

A state passes if p − 2 tests all equal 3/(D+2), where D = pⁿ. The tests see a cubic form f only up to multiplying f by a scalar. If every multiple of f can be undone by a linear change of variables, all the tests are equal, so one real parameter is enough. In one variable, x³ has this property only when p ≡ 2 (mod 3). In two variables, x²y has it at every prime: replace y by λy.

## Where to challenge it

1. **Lemma 3:** the criterion for n qudits, in particular the identity for K_c and the orbits with [u,v] = 0.
2. **Lemma 5:** the zero patterns, especially (c) and (e).
3. **Proposition 6:** the cancellation of the (3,0) and (0,3) terms when 1 + s + s² = 0. This is why the coefficient i is needed.
4. **Block 3:** the change of variables from a³ − 36ab² to x³ − y³, and the average of S(c)².

## Checks

    python3 -B verify_one_orbit.py

This needs Python 3.10+ and NumPy, and takes about 15 seconds. The last line should read `All checks passed`. It includes exact integer checks of the counts used in the proof, numerical checks in 17 cases, and two controls that must fail.

[brute.c](brute.c) is optional. It averages over all 5.85 billion two-qudit Clifford elements at p = 5 without using any of the theory. See [brute.txt](brute.txt). These checks support the proof. They do not replace it.

## Addendum: a much smaller design

[Addendum.pdf](Addendum.pdf) proves that the same state works under a much smaller Clifford subgroup, the one built from the field with p^k elements. For even n the design then has at most (6/5)·D^6.5 states, a fixed power of D. It also shows why this construction cannot extend directly to composite local dimensions. Check it with `python3 -B verify_small_group.py` (about 3 minutes, log in [small-group-log.txt](small-group-log.txt)).

## Addendum 2: an exact 3-design made of measurement bases

[Addendum-2.pdf](Addendum-2.pdf) gives a weighted exact 3-design for every D = pⁿ with p ≥ 5 and every n ≥ 1. It uses at most D³ + 1 bases and D⁴ + D states and consists of explicit orthonormal bases, so it can be used directly as a random measurement. Check it with `python3 -B verify_bases.py` (about 1 second, log in [bases-log.txt](bases-log.txt)). Yang, Chen and Zhu [study shadow estimation](https://arxiv.org/abs/2606.20003). Here the positive weights give the exact Haar third moment. This mixture leaves the single-orbit question above open.

**Sampling and scope.** Choose the MUB branch with probability (D − 4)/(D² − 4). Conditional on the branch, choose a uniform index from D + 1 mutually unbiased bases or D³ − D cubic settings. Exact rejection sampling takes O(n) base-p digits on average. A fixed budget of 3n digits cannot generate those uniform indices. The cubic average 2/D applies to s outside {0, −1}. At the two excluded values it equals 1. The strict variance comparison assumes a nonzero traceless Hermitian observable.

## Composite dimensions

[Composite.pdf](Composite.pdf) proves, with exact computer-checked certificates, that one Clifford orbit is enough for a single system of every squarefree composite dimension from 6 to 57 (18 dimensions, including 35). Run these commands from the repository root. The exact verifier uses the Python standard library. The optional brute-force comparison through dimension 42 requires NumPy. Logs of the three commands are in [composite-log.txt](composite-log.txt), [span-log.txt](span-log.txt) and [brute-log.txt](brute-log.txt).

    python3 -B verify_composite.py witnesses.json
    python3 -B check_span.py
    python3 brute_composite.py witnesses.json 42

`check_span.py` checks exactly, for every odd prime that occurs, that the equations used are sufficient (a few seconds). For odd squarefree d an equivalent criterion was already in [mixed-tests.md](https://github.com/FatManLean/Single-Clifford-Orbit-3-Designs/blob/main/Dense_Check/mixed-tests.md), which left existence open. `find.py` shows how the solutions were found. It is not needed to verify them.

## Every number of particles in small composite dimensions

[Every-n.pdf](Every-n/Every-n.pdf) has two parts that overlap. A probabilistic argument covers all n from a threshold n₀(d) on, for example 10 for d = 4 and 6, and 7 for d = 9. Sections 8 to 10 sharpen it for d = 12, 16, 18, 20 and 24. Exact certificates cover the smaller n. Both use one explicit list of tests that decides the question for every d and n. The argument sharpens Section 16 of [cyclic-clifford-orbits](https://github.com/FatManLean/cyclic-clifford-orbits), which gave n ≥ 28. It does not use that paper's n ≥ 28 theorem.

Run these commands from the `Every-n` folder. The exact verifiers need Python and g++. With `--pure` they need only Python, which is slow for large d. The cross-check needs NumPy and SciPy.

    python3 -B threshold.py 4 6 8 9 10 14 15 21 25
    python3 -B verify.py blocks.json
    python3 -B verify_single.py single.json
    python3 -B crosscheck.py

For one particle the pattern should not be extrapolated: at d = 1260 there are 2708 independent equations and only 2518 real unknowns.

Section 5 of the paper works toward every d at once. It gives the explicit threshold N(d) for every composite d, certifies n = 2 for every composite d up to 40, and shows that for d = 2m with m odd only the reduced state on the odd part matters.

**Section 6 settles d = 2q, q prime, for every n ≥ 7, uniformly in q.** The two equations that fix the Schmidt spectrum across 2 × q are split off: they are the only ones that see the small sector that blocked a uniform argument, and they depend only on the eigenvalues of a Wishart matrix, so their part of the bound is computed exactly as a rational function of qⁿ. The remaining equations get a bound that improves with q. Counting the tests fixed by permutations gives the exact number of equations, about 2q/3. For d = 2q this also gives n = 6 when q ≥ 59 and n = 5 when q ≥ 3511; n = 4 is out of reach of this method. With certificates for the smaller n, d = 6, 10, 14 and 22 are settled for every n.

**Section 7 extends this to every d = pq with p < q odd primes.** The equations that see the small sector are now those invariant under the Clifford group of the p part times all unitaries of the q part. They are not Schmidt-spectrum equations, but their number depends only on p, so a cruder bound on their block still works uniformly in q. This gives every n ≥ 7 for every such d, every n ≥ 6 when p ≥ 5, every n ≥ 4 when p ≥ 13 and every n ≥ 3 when p ≥ 79, plus n = 3 for 17 ≤ p ≤ 73 and q above a bound listed in the paper. With Section 6, one orbit suffices for every product of two distinct primes and every n ≥ 7.

    python3 -B every_d.py 4 6 9 12 25 49 121 1024 2310
    python3 -B reduction_check.py
    python3 -B nomass_check.py
    python3 -B nomass_pq_check.py 15 21 33 35   # needs NumPy and SciPy, about a minute
    python3 -B sector_check.py
    python3 -B fixcount.py                      # fixed tests and equation counts, a few minutes
    python3 -B schmidt_mc.py 3 5 4000          # Monte Carlo check of the exact Schmidt moments, needs NumPy
    python3 -B two_q.py crude   9 11  4 3/2    # each two_q.py run takes under a minute
    python3 -B two_q.py uniform 8 11  5 2
    python3 -B two_q.py uniform 7 11  3 2
    python3 -B two_q.py uniform 6 59  11/4 13/8
    python3 -B two_q.py uniform 5 3511 4 7/4
    python3 -B pq.py uniform 3 7 5 7/2 4      # each pq.py run takes about a second
    python3 -B pq.py uniform 5 6 7 10 10
    python3 -B pq.py uniform 5 5 11 4 4
    python3 -B pq.py uniform 7 5 11 8 10
    python3 -B pq.py uniform 7 4 59 7/2 3
    python3 -B pq.py uniform 11 4 13 7/2 6
    python3 -B pq.py joint 13 4 3 6
    python3 -B pq.py joint 77 3 5/2 10

The n = 3 table of the paper (output in [pq-log.txt](Every-n/pq-log.txt)):

    for a in "17 3 3571 7/2 3" "19 3 1597 3 4" "23 3 383 5/2 5" "29 3 173 5/2 6" "31 3 163 5/2 8" \
             "37 3 109 5/2 8" "41 3 89 5/2 8" "43 3 89 5/2 8" "47 3 79 5/2 8" "53 3 67 5/2 8" \
             "59 3 71 5/2 10" "61 3 71 5/2 10" "67 3 73 5/2 10" "71 3 79 3 10" "73 3 79 5/2 10"; do
        python3 -B pq.py uniform $a; done

**Section 8 settles d = 12 for every n.** The earlier bounds assume that all of an equation's weight sits in the smallest sector. Section 8 computes the actual share exactly, for any number of particles, by a product formula over particles (about a third, not all of it). It also bounds each contraction graph separately, and combines the pieces in quadrature. For d = 12 this gives the missing cases n = 9, 10 and 11, so with the certificates for n ≤ 8 and the probabilistic argument from n = 12 on, d = 12 is settled for every n. At d = 15, n = 7 the same bound is 0.343 where Section 7 gives 0.882.

    python3 -B refined.py 12 3 9  5/2 23/2      # each run about 2 minutes; also n = 10 and 11
    python3 -B refined_check.py                 # product formula against brute force, needs SciPy
    python3 -B audit/realcheck.py 4 4           # the weight factors on actual real tensors, needs NumPy

**Section 9 settles d = 16 for every n and extends this to d = 18, 20 and 24.** Two changes: the sector shares are computed separately over the coprime factors of d and multiplied, about 600 times faster, and the classes of equations are defined by exact kernels (the equations with no weight in the order-2 sector, and the rest), which the program checks directly instead of relying on a lemma. At d = 24 the class that sees the smallest sector drops from 22 equations to 8. This covers 8 ≤ n ≤ 11 for d = 18 and 20 and 9 ≤ n ≤ 13 for d = 24, where the threshold of Section 3 took over at 12 and 14 ([Prime-Powers](#prime-power-local-dimensions) lowers it to 10, 11 and 12). For d = 16 it covers 9 ≤ n ≤ 11, which includes the last two open cases, n = 9 (bound 0.701) and n = 10 (0.397); the [Prime-Powers](#prime-power-local-dimensions) certificates cover 3 ≤ n ≤ 8. Certificates cover d = 18 at n = 3, 4, 5 and d = 20 at n = 3, 4. Section 10 settles the rest.

    python3 -B refined_classes.py 2 9 "[[2]]" 8 7/2 7     # d = 18 = 2 * 9, n = 8; all runs in refined_classes-log.txt
    python3 -B refined_classes.py 16 1 "[[2]]" 9 3 8      # d = 16, n = 9; also 10 5 14 and 11 10 32
    python3 -B refined_parts_check.py                     # against refined_sectors.py at d = 12
    python3 -B refined_parts_brute.py                     # brute force at d = 4, 8, 16, about a minute

**Section 10 settles d = 18, 20 and 24 for every n.** The earlier bounds multiply the worst equation of a class by the number of equations in it, and put all of an equation's weight in one sector on every pair of edges at once. Section 10 sums over each class exactly and follows the pairs of edges sector by sector. This covers n = 6, 7 for d = 18 and 20 and n = 6, 7, 8 for d = 24. The largest bound is 0.908, and anything below 1 is enough. For the smaller n a new kind of trial state, a sum of two or three product terms over three or more particles, gives exact certificates for d = 20 at n = 5 and d = 24 at n = 3, 4, 5.

    python3 -B pair_bound.py 2 9 6 A6=5.74 B6=4.05 A4=6.2 B4=10.7    # d = 18 = 2 * 9, n = 6, about 3 minutes; all runs in pair_bound-log.txt
    python3 -B pair_check.py                                         # shares, graph counts and exact contractions in small cases, needs SciPy and mpmath
    python3 -B search/find_spread.py 24 3 2 3000 1 out.json          # how the new certificates were found, not needed to check them

**Second check of Section 7.** The folder [audit](Every-n/audit) repeats its steps with separately written code: the list of tests, the bound itself in more than 2000 cases, and the sizes and variances the proof relies on, measured directly in small cases. Everything agreed ([log](Every-n/audit/audit-log.txt)). This was also done by Claude, so it does not replace independent review.

    python3 -B audit/tests2.py
    python3 -B audit/bound2.py                 # needs mpmath, about 2 minutes
    python3 -B audit/flattening2.py 3 5 1 6    # needs NumPy and SciPy
    python3 -B audit/variance2.py 3 5 200 0    # needs NumPy and gcc, about 4 minutes
    python3 -B audit/wishart2.py 7 11 1500     # Section 6 at n = 7, q = 11, needs NumPy and mpmath

## Prime-power local dimensions

[Prime-Powers.pdf](Prime-Powers/Prime-Powers.pdf) (research draft, 24 December 2026) lowers the particle thresholds of [Every-n.pdf](Every-n/Every-n.pdf) for local dimensions divisible by a square.

The bound in Every-n charged every equation with the smallest invariant space of Weyl operators, which has dimension about p^(2n) for the least prime p. Here the equations are sorted by the order of the Weyl operators they actually see. Each class gets its own constant, and its size is counted exactly by Burnside's lemma over the prime powers in d. A new lemma bounds the invariant subspaces of charge ±2 and ±3, which the sorting would otherwise run into.

| Local dimension d | One orbit is enough for |
| --- | --- |
| p^k, every prime p, 2 ≤ k ≤ 9 | every n ≥ 13 |
| p^k, p ≥ 3, 2 ≤ k ≤ 6 | every n ≥ 9 |
| p^k, p ≥ 5, 2 ≤ k ≤ 4 | every n ≥ 7 |
| p², p ≥ 11 (p ≥ 29) | every n ≥ 5 (n ≥ 4) |
| every composite d ≤ 100 | every n ≥ n₁(d), and n₁(d) ≤ 12 (Table 1 of the paper; Every-n gave up to 21) |
| 16, 18, 20, 24 | n ≥ 11, 10, 11, 12 (Theorem 10 of Every-n: 12, 12, 12, 14) |

New exact certificates, found by continuation in the number of particles: d = 16 for 3 ≤ n ≤ 8, d = 18 for 3 ≤ n ≤ 5, and d = 12 for n = 10 (an independent check of Section 8 of Every-n, which settles d = 12). For d = 16 this leaves n = 9, 10, where continuation ran into folds; Section 9 of Every-n settles both. For d = 18 it leaves 6 ≤ n ≤ 9, and Sections 9 and 10 of Every-n settle these.

Run these from the `Prime-Powers` folder. They need the `Every-n` folder next to it.

    python3 -B check_bounds.py             # every composite d <= 100, exact arithmetic, about a minute
    python3 -B uniform.py 2,5,13 11,2,5     # uniform statements for d = p^k (see uniform-log.txt for the full list)
    python3 -B traces.py                    # class sizes for prime powers against direct enumeration
    python3 -B charge_check.py              # the charge lemma, numerically, needs NumPy
    python3 -B ../Every-n/verify.py blocks-new.json    # the new certificates, about half an hour

## How strong can one orbit be? Exact 4- and 5-designs

[Design-Strength.pdf](Design-Strength/Design-Strength.pdf) (research draft, 23 December 2026) answers this for Clifford orbits.

**The limit.** By a theorem of Bannai on group orbits, one Clifford orbit is never a 4-design when d is composite, never a 6-design when d is an odd prime and never an 8-design for qubits, for any n. More generally an exact 2s-design needs at least as many orbits as there are independent invariants of degree s.

**The limit is reached.** For large n one orbit is an exact 3-design for composite d, an exact 5-design for odd primes and an exact 7-design for qubits. In particular, for large n one Clifford orbit can be an exact 4-design if and only if d is prime, and in general the least number of orbits for a 4-design is ⌈τ(d)/2⌉, with τ(d) the number of divisors.

| Result | Status |
| --- | --- |
| One orbit, 4-design, odd prime d | every n ≥ 16 (n ≥ 12, 11, 9, 9 for d = 5, 7, 11, 13) |
| One orbit, 5-design, odd prime d | every n ≥ 25 (n ≥ 24, 18 for d = 3, 5) |
| One orbit, 4-design, qutrits | **every n ≥ 1**, by a winding-number argument |
| Exact certificates | 5-designs for one qutrit, two qutrits and one ququint; 4-designs for two ququints and for d = 7 |
| Product fiducials | impossible for 4-designs, except with a qutrit factor or for two ququints |
| Weighted 3-design in every dimension D | (1/4 + o(1))·D⁴ states, 57,417 at D = 19 (Addendum 2: D⁴ + D = 130,340, for D = pⁿ, p ≥ 5) |

The so-called Clifford 4-design barrier is a statement about the group, not about orbits: the Clifford group is not a unitary 4-design, but special orbits are exact 4-designs. For qubits this was shown by Zhu, Kueng, Grassl and Gross ([arXiv:1609.08172](https://arxiv.org/abs/1609.08172)). In a short search we did not find the qudit statements above.

Run these from the `Design-Strength` folder.

    python3 -B verify45.py certs45.json     # exact certificates, standard library, about a minute
    python3 -B brute45.py certs45.json      # whole Clifford group, no theory, needs NumPy, about a minute
    python3 -B thresholds45.py              # Theorem 4, exact arithmetic, a few minutes
    python3 -B qutrit_check.py              # formulas of Section 5 for n <= 6, needs NumPy
    python3 -B small3.py 20                 # the D^4/4 construction for D <= 20, needs NumPy
    python3 -B orbit_count.py               # numbers of orbits for one particle, numerical, needs SciPy, about ten minutes

The derivations in Lemmas 13 and 14 (qutrits) are sketched in the paper and checked numerically for n ≤ 6 only.

## File integrity

Run the following command from the repository root to check the other 149 files.

    sha256sum -c SHA256SUMS

## License

Everything in this repository, including the papers, notes, data and code, is licensed under [Apache License 2.0](LICENSE). Anyone may use, copy, modify and distribute it for any purpose under the terms of that license, with credit. Suggested attribution: FatManLean (2026), Multi-Qudit-Clifford-Orbit-Designs, https://github.com/FatManLean/Multi-Qudit-Clifford-Orbit-Designs, Apache 2.0.
