"""A small synthetic pyAT storage ring for the engine suite and its fixture machine.

:func:`synthetic_ring` builds the base ring: :data:`CELLS` FODO cells, each
holding two dipoles, a focusing and a defocusing quadrupole, two sextupoles, a
horizontal and a vertical corrector and a monitor, closed by one active RF
cavity. Every element name is unique, so a name is an element id. The ring
states its energy, radiates and is solved in 6D: it has a closed orbit and
non-zero horizontal dispersion at every monitor.

:func:`ring_variant` returns the rings the engine must tell apart from the base
one: solved in 4D, without an energy, with one family name used twice, and with
a ``UUID`` on every element. :func:`save_deck` writes any of them as a deck
file ``at.load_lattice`` reads.

Nothing here imports ``osprey`` or ``dt4acc_lib``.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal

import at
import numpy as np

__all__ = [
    "CELLS",
    "ENERGY_EV",
    "HARMONIC_NUMBER",
    "HORIZONTAL_CORRECTORS",
    "MONITORS",
    "QUADRUPOLES",
    "REPEATED_NAME",
    "RF_CAVITY",
    "SEXTUPOLES",
    "UUID_NAMESPACE",
    "VERTICAL_CORRECTORS",
    "VariantKind",
    "element_uuid",
    "ring_variant",
    "save_deck",
    "synthetic_ring",
]

#: Number of FODO cells; the dipoles of all cells close the ring.
CELLS = 8
#: Beam energy in eV, stated by the lattice and by the RF cavity.
ENERGY_EV = 1.0e9
#: RF harmonic number; the cavity frequency follows from the circumference.
HARMONIC_NUMBER = 32
#: RF cavity voltage in V, well above the energy lost per turn (about 35 kV).
RF_VOLTAGE_V = 1.0e5
#: Quadrupole gradient magnitude in m^-2; the ring's tunes are near (0.86, 0.08).
QUAD_K = 1.6

#: Family name of the single RF cavity.
RF_CAVITY = "RF"

_CELL_IDS = [f"{cell:02d}" for cell in range(1, CELLS + 1)]
#: Quadrupole names, focusing then defocusing per cell, in ring order.
QUADRUPOLES = tuple(name for c in _CELL_IDS for name in (f"QF_{c}", f"QD_{c}"))
#: Sextupole names, in ring order.
SEXTUPOLES = tuple(name for c in _CELL_IDS for name in (f"SF_{c}", f"SD_{c}"))
#: Horizontal corrector names, one per cell.
HORIZONTAL_CORRECTORS = tuple(f"HCM_{c}" for c in _CELL_IDS)
#: Vertical corrector names, one per cell.
VERTICAL_CORRECTORS = tuple(f"VCM_{c}" for c in _CELL_IDS)
#: Monitor names, one per cell, each in a dispersive straight.
MONITORS = tuple(f"BPM_{c}" for c in _CELL_IDS)

#: The family name the ``repeated_name`` variant gives to a second element too:
#: ``QF_02`` is renamed to it.
REPEATED_NAME = "QF_01"

#: Namespace of the ``UUID`` attributes; see :func:`element_uuid`.
UUID_NAMESPACE = uuid.UUID("6f1c2a52-6a8e-4d0b-9a57-0c1d6f3e8b10")

VariantKind = Literal["4d", "no_energy", "repeated_name", "uuid"]


def _cell(c: str, bend_angle: float) -> list[at.Element]:
    """One FODO cell; the monitor and correctors sit next to the focusing quadrupole."""
    return [
        at.Quadrupole(f"QF_{c}", 0.25, QUAD_K),
        at.Drift(f"DA_{c}", 0.3),
        at.Sextupole(f"SF_{c}", 0.1, 0.0),
        at.Corrector(f"HCM_{c}", 0.0, [0.0, 0.0]),
        at.Monitor(f"BPM_{c}"),
        at.Drift(f"DB_{c}", 0.2),
        at.Dipole(f"BA_{c}", 1.0, bend_angle),
        at.Drift(f"DC_{c}", 0.3),
        at.Quadrupole(f"QD_{c}", 0.25, -QUAD_K),
        at.Drift(f"DD_{c}", 0.3),
        at.Sextupole(f"SD_{c}", 0.1, 0.0),
        at.Corrector(f"VCM_{c}", 0.0, [0.0, 0.0]),
        at.Drift(f"DE_{c}", 0.2),
        at.Dipole(f"BB_{c}", 1.0, bend_angle),
        at.Drift(f"DF_{c}", 0.3),
    ]


def synthetic_ring() -> at.Lattice:
    """A new, stable 6D ring with unique element names and an energy.

    Every call builds a fresh lattice, so a test may change it freely.
    """
    bend_angle = 2.0 * np.pi / (2 * CELLS)
    elements = [element for c in _CELL_IDS for element in _cell(c, bend_angle)]
    circumference = sum(float(element.Length) for element in elements)
    frequency = HARMONIC_NUMBER * at.clight / circumference
    elements.append(
        at.RFCavity(RF_CAVITY, 0.0, RF_VOLTAGE_V, frequency, HARMONIC_NUMBER, ENERGY_EV)
    )
    ring = at.Lattice(elements, name="synthetic", energy=ENERGY_EV, periodicity=1)
    ring.enable_6d()
    return ring


def element_uuid(family_name: str) -> str:
    """The ``UUID`` the ``uuid`` variant gives the element named ``family_name``."""
    return str(uuid.uuid5(UUID_NAMESPACE, family_name))


def ring_variant(kind: VariantKind) -> at.Lattice:
    """A new copy of the base ring changed in one way.

    - ``4d``: the cavity is passive and nothing radiates; ``is_6d`` is false.
    - ``no_energy``: neither the lattice nor any element states an energy. The
      cavity, which pyAT cannot build without one, is replaced by a marker of
      the same name. Reading ``energy`` raises, and a deck saved from it does
      not load (``at.load_lattice`` raises ``AtError``).
    - ``repeated_name``: ``QF_02`` is renamed :data:`REPEATED_NAME`, so two
      elements carry that family name.
    - ``uuid``: every element carries a ``UUID`` (:func:`element_uuid` of its
      family name); family names stay unique.
    """
    ring = synthetic_ring()
    if kind == "4d":
        ring.disable_6d()
    elif kind == "no_energy":
        ring.disable_6d()
        index = ring.get_uint32_index(RF_CAVITY)[0]
        ring[index] = at.Marker(RF_CAVITY)
        for element in ring:
            if hasattr(element, "Energy"):
                del element.Energy
        del ring._energy
    elif kind == "repeated_name":
        index = ring.get_uint32_index("QF_02")[0]
        ring[index].FamName = REPEATED_NAME
    elif kind == "uuid":
        for element in ring:
            element.UUID = element_uuid(element.FamName)
    else:
        raise ValueError(f"unknown ring variant {kind!r}")
    return ring


def save_deck(ring: at.Lattice, path: Path) -> Path:
    """Write ``ring`` to ``path`` as a pyAT JSON deck and return the path.

    JSON is the one format pyAT writes for every variant, the ring without an
    energy included.
    """
    if path.suffix != ".json":
        raise ValueError(f"a synthetic deck is written as .json, not {path.name}")
    ring.save(path)
    return path
