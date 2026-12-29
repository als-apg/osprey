`closed_orbit` here is the entrance coordinates `[x, px, y, py, dp, ct]` the
trajectory starts from, not a closed orbit.

```python
import at, numpy as np

lattice = at.load_lattice("{line_deck_path}")
twiss_in = {
    "beta": np.array({line_deck_beta}),
    "alpha": np.array({line_deck_alpha}),
    "dispersion": np.array({line_deck_dispersion}),
    "closed_orbit": np.array({line_deck_closed_orbit}),
}
monitors = [i for i, el in enumerate(lattice) if isinstance(el, at.Monitor)]

# Line optics at the monitors, propagated from the entrance (a 4D copy; the
# loaded lattice is left as it is):
_, _, elemdata = at.get_optics(
    lattice.disable_6d(copy=True), refpts=monitors, twiss_in=twiss_in
)
beta = elemdata.beta             # (len(monitors), 2) beta_x, beta_y
disp = elemdata.dispersion

# Trajectory: one particle tracked once from the entrance coordinates.
r_in = twiss_in["closed_orbit"].reshape(6, 1).copy()
r_out, _, data = at.lattice_track(lattice, r_in, refpts=monitors, losses=True)
if np.any(data["loss_map"].islost):
    raise ValueError("The particle is lost in the line.")
x = r_out[0, 0, :, 0]            # horizontal position at each monitor
y = r_out[2, 0, :, 0]            # vertical position at each monitor
if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
    raise ValueError("Line optics or trajectory are non-finite.")
```

For another line, load its deck and use its own `twiss_in` from the list above. Rows
of `elemdata` and of `r_out`'s third axis follow `monitors`, in that order. If the
particle is lost or a value is non-finite, report that plainly.
