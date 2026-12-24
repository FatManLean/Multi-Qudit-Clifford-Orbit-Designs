# Search scripts

How the certificates were found. Nothing here is needed to check them. These are working scripts with little cleanup. They need NumPy, SciPy, Numba and mpmath, and expect the files of the parent folder on the Python path.

- `find_blocks.py`, `fastblk.py`, `blk.py`, `sup2.py`, `tests.py`: Levenberg-Marquardt search for the two-particle blocks
- `refine_blocks.py`: turns a floating-point solution into an exact record
- `find_two.py`: the two-particle search and certification of Section 5
- `find_signed.py`: search with signed blocks, used for d = 21 and d = 22 with n = 3 to 7
- `find_single.py`, `refine_single.py`: the same for one particle
- `find_spread.py`, `spread_fj.cpp`: search and certification with product terms over three or more particles (Section 10), used for d = 20 with n = 5 and d = 24 with n = 3, 4, 5. For d = 24, n = 5 the call is `find_spread.py 24 5 3:3+3:2 14000 10 out.json`. It needs g++
- `irreps.py`: dimensions of the irreducible constituents of the symmetric cube, a numerical check of Lemma 6
- `count1.py`: number of independent tests for one particle
