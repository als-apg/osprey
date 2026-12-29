## The 4D Recipe (use for linear optics and closed orbit)

A loaded lattice may carry radiation/RF (6D). Linear-optics and closed-orbit
computations (`at.find_orbit4`, `at.get_optics`) require a **4D** lattice. Make a 4D
copy — never mutate the loaded lattice in place across the whole map:

```python
import copy, at, numpy as np

lattice = at.load_lattice("{ring_deck_path}")
lattice4d = copy.deepcopy(lattice)
lattice4d.disable_6d()          # in-place on the COPY, before any linear-optics call
```

Use **`lattice4d.disable_6d()`** — do **not** reach for `at.set_radiation` or hand-toggle
`PassMethod`s. Reserve the untouched 6D `lattice` only for explicitly 6D questions
(equilibrium emittance, energy spread, synchrotron tune); when you answer a 6D
question, say in prose that it was computed on the 6D lattice.

## Inline Stability Guards (pyAT fails silently as NaN)

pyAT can return **NaN without raising** when the lattice is unstable or the solver
does not converge. Guard every optics/orbit result before trusting it:

```python
orbit4, _ = at.find_orbit4(lattice4d)
if not np.all(np.isfinite(orbit4)):
    raise ValueError("Closed orbit did not converge (non-finite) — lattice unstable.")

# One-turn (transverse) map trace test: |trace| must be < 2 per plane for stability.
m44, _ = at.find_m44(lattice4d)
tr_x = np.trace(m44[:2, :2])
tr_y = np.trace(m44[2:, 2:])
if not (np.isfinite(tr_x) and np.isfinite(tr_y)):
    raise ValueError("One-turn map is non-finite — no stable optics.")
if abs(tr_x) >= 2 or abs(tr_y) >= 2:
    raise ValueError(f"Unstable optics: |trace|>=2 (x={tr_x:.4f}, y={tr_y:.4f}).")
```

If a guard trips, **report the instability honestly** ("the optics are unstable /
did not converge") rather than reporting whatever NaN-tainted numbers came out. This
is a real, useful answer — never paper over it with fabricated values.
