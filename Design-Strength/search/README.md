# Search scripts

How the fiducials in `certs45.json` were found. Nothing here is needed to check them. They need NumPy and SciPy.

- `lagr.py`: stochastic Lagrangian subspaces by a neighbour search (an independent construction; `verify45.py` builds them differently)
- `tt.py`, `srch.py`: least-squares search for real or complex fiducials, n = 1, 2
- `p5t5.py`: the same for d = 5, t = 5
- `make45.py`: floating-point solution to exact record (run from the parent folder)
