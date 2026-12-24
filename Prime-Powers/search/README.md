# Search scripts

How the new certificates in `blocks-new.json` were found. Nothing here is needed to check them. Working scripts with little cleanup; they need NumPy, SciPy and Numba, and the `Every-n` folder (its `search` scripts and `verify.py`).

- `find_mix.py`: Levenberg-Marquardt search with mixed signed blocks (d = 18, n = 5)
- `cont.py`, `cont2.py`: continuation in a real number of particles, from a certified record to the next integer of the same parity, then exact refinement (d = 16, n = 7; d = 12, n = 10)
- `cont3.py`: the same, adding a one-particle factor whose power grows from 0 (odd n from even n)
- `even16.py`: re-solve the two-particle block of an odd-n record at n - 1, then continue (d = 16, n = 8)
- `refine_one.py`: refine and certify a saved floating-point solution (d = 18, n = 5)

The records for d = 16, n = 3 to 6 and d = 18, n = 3, 4 came from `Every-n/search/find_signed.py`.
