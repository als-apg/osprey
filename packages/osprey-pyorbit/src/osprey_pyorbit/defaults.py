"""The values the ``pyorbit`` settings block takes for each key it leaves out.

These are the serving profile: the tracking fidelity a model gets unless its
settings state otherwise, and the particle a beam is made of. The fidelity
values are the smallest that keep the acceptance bands on the reference
deck's path up to its first field-map cavity, the size band at 20 %
(``tests/engines/pyorbit_acceptance/test_serving.py`` states the
measurement); a new measurement changes the values here, never the keys.

The initial beam -- its kinetic energy and its Twiss parameters and
emittances per plane -- has no default: it is the facility's to state.
"""

from __future__ import annotations

#: The number of macro-particles a bunch is tracked with.
PARTICLES = 1_000

#: The beam current in mA; 0 tracks a bunch that carries no space charge.
CURRENT_MA = 0.0

#: The space-charge calculation of a beam that carries a current: ``off``,
#: ``ellipse`` or ``fft3d``.
SPACE_CHARGE = "ellipse"

#: The seed of the bunch's random generator, so a rebuild tracks the same bunch.
SEED = 1

#: The aperture radius in m of an element the deck states no aperture for.
APERTURE_M = 0.02

#: The rest energy of the beam's particle in MeV: a proton.
MASS_MEV = 938.27208816

#: The charge of the beam's particle in units of the elementary charge: a proton.
CHARGE = 1.0
