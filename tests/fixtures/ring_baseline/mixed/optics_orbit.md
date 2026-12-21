## Optics and Orbit Recipes

```python
# Linear optics at every element (tunes, beta, alpha, dispersion, phase):
_, latticedata, elemdata = at.get_optics(lattice4d, refpts=range(len(lattice4d)))
tunes = latticedata.tune         # fractional tunes [nu_x, nu_y]
beta  = elemdata.beta            # (N, 2) beta_x, beta_y along the lattice
disp  = elemdata.dispersion      # dispersion function
```

`get_optics` returns three values, in this order: the optics at the ring entrance, the
ring-wide data (`latticedata`: `tune`, `chromaticity`) and the per-element rows
(`elemdata`). Only the second carries the tunes. Do not derive a tune from
`elemdata.mu`: a row holds the phase at its element's entrance, so the last row is
short of a full turn.

`elemdata` has one row per entry of `refpts`, in that order. With
`refpts=range(len(lattice4d))` a row's index is the element's index in the lattice, so
`elemdata.beta[idx[0]]` is the value at the named element. With a shorter
`refpts` (only the monitors, say) index by the element's position *within that
list*, never by its index in the lattice: the two agree only by accident.

Report tunes as computed (state whether integer part is included); compare tunes
modulo 1 when checking against a reference. `find_orbit4` gives the 4D closed orbit;
`get_optics` on the 4D lattice gives beta/alpha/dispersion/phase.

For chromaticity, call `at.get_optics(lattice4d, get_chrom=True, dp=1e-6)` and read
`latticedata.chromaticity`.
