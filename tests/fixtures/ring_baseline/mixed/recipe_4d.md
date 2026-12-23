## The 4D Recipe (use for linear optics and closed orbit)

A loaded lattice may carry radiation/RF (6D). Linear-optics and closed-orbit
computations (`at.find_orbit4`, `at.get_optics`) require a **4D** lattice. Make a 4D
copy — never mutate the loaded lattice in place across the whole map:

```python
import copy, at, numpy as np

lattice = at.load_lattice("build/data/simulator/decks/BR.json")
lattice4d = copy.deepcopy(lattice)
lattice4d.disable_6d()          # in-place on the COPY, before any linear-optics call
```

Use **`lattice4d.disable_6d()`** — do **not** reach for `at.set_radiation` or hand-toggle
`PassMethod`s. Reserve the untouched 6D `lattice` only for explicitly 6D questions
(equilibrium emittance, energy spread, synchrotron tune); when you answer a 6D
question, say in prose that it was computed on the 6D lattice.
