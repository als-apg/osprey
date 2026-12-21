"""Small pyAML configurations written for the pyaml import's tests.

pyAML drives a corrector through ``PolynomB``, so the ring's correctors are
short empty sextupoles that also carry a ``KickAngle`` for the facility's
engine.

:func:`ring` is a stable four-cell FODO ring whose every element the facility
file can hold: its magnets are named after their setpoints, as the pyAML view
names them, and its tools after the measurement kinds' tools.
:func:`write_configuration` writes a configuration and its lattice into a
directory. A gap fixture is :func:`ring` with one change.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

__all__ = ["CELLS", "ENERGY", "LATTICE", "ring", "write_configuration"]

#: The ring's cells; each holds one magnet of every kind and two BPMs.
CELLS = 4
#: The beam energy, in eV.
ENERGY = 3.0e9
#: The lattice file beside the configuration.
LATTICE = "ring.json"

#: Each of the ring's two bends per cell.
_ANGLE = math.pi / CELLS


def _lattice() -> Any:
    import at

    elements: list[Any] = []
    for cell in range(1, CELLS + 1):
        elements += [
            at.Quadrupole(f"QF{cell}", 0.3, 0.6),
            at.Drift(f"D{cell}A", 0.4),
            at.Octupole(f"OC{cell}", 0.0, [0.0] * 4, [0.0] * 4),
            at.Sextupole(f"SF{cell}", 0.2, 5.0),
            at.Drift(f"D{cell}B", 0.4),
            at.Sextupole(f"HC{cell}", 0.1, 0.0, KickAngle=[0.0, 0.0]),
            at.Monitor(f"BPM{cell}A"),
            at.Dipole(f"B{cell}A", 0.8, _ANGLE),
            at.Quadrupole(f"QD{cell}", 0.3, -0.6),
            at.Drift(f"D{cell}D", 0.4),
            at.Sextupole(f"SD{cell}", 0.2, -5.0),
            at.Drift(f"D{cell}E", 0.4),
            at.Sextupole(f"VC{cell}", 0.1, 0.0, KickAngle=[0.0, 0.0]),
            at.Monitor(f"BPM{cell}B"),
            at.Dipole(f"B{cell}B", 0.8, _ANGLE),
        ]
    elements.append(at.RFCavity("CAV", 0.0, 1.0e6, 0.0, 10, ENERGY))
    lattice = at.Lattice(elements, name="ring", energy=ENERGY, periodicity=1)
    lattice.set_rf_frequency()
    return lattice


def _magnet(kind: str, name: str, model: dict[str, Any]) -> dict[str, Any]:
    return {"type": f"pyaml.magnet.{kind}", "name": name, "lattice_names": name, "model": model}


def _linear(setpoint: str, unit: str, **values: Any) -> dict[str, Any]:
    return {
        "type": "pyaml.magnet.linear_model",
        "unit": unit,
        "hardware_unit": "A",
        "powerconverter": setpoint,
        **values,
    }


def ring() -> dict[str, Any]:
    """The mappable configuration: every element expressible, every name the view's.

    A ``QD`` is on a power supply's setpoint, so its name is not its address.
    """
    devices: list[dict[str, Any]] = []
    for cell in range(1, CELLS + 1):
        devices += [
            _magnet(
                "quadrupole",
                f"QF{cell}",
                _linear(
                    f"(QF{cell}_RB, QF{cell})",
                    "1/m",
                    calibration_factor=0.012,
                    calibration_offset=0.5,
                ),
            ),
            _magnet(
                "quadrupole",
                f"QD{cell}",
                _linear(f"PS:QD{cell}:SP[A]", "1/m", calibration_factor=-0.012),
            ),
            _magnet(
                "sextupole",
                f"SF{cell}",
                _linear(
                    f"SF{cell}[A]",
                    "1/m2",
                    curve={
                        "type": "pyaml.magnet.inline_curve",
                        "mat": [[0.0, 0.0], [50.0, 1.1], [100.0, 2.4], [150.0, 3.5]],
                    },
                    calibration_factor=1.0,
                ),
            ),
            _magnet(
                "sextupole",
                f"SD{cell}",
                _linear(f"SD{cell}[A]", "1/m2", calibration_factor=-0.03),
            ),
            _magnet(
                "hcorrector",
                f"HC{cell}",
                _linear(f"HC{cell}[A]", "rad", calibration_factor=2.0e-4),
            ),
            _magnet(
                "vcorrector",
                f"VC{cell}",
                {
                    "type": "pyaml.magnet.identity_model",
                    "unit": "rad",
                    "powerconverter": f"VC{cell}",
                },
            ),
        ]
        for side in ("A", "B"):
            name = f"BPM{cell}{side}"
            devices.append(
                {
                    "type": "pyaml.diagnostics.bpm",
                    "name": name,
                    "lattice_names": name,
                    "x_pos": f"{name}:X[mm]",
                    "y_pos": f"{name}:Y[mm]",
                }
            )
    devices += [
        {
            "type": "pyaml.rf.rf_plant",
            "name": "DEFAULT_RF_PLANT",
            "masterclock": "RF:FREQ[kHz]",
        },
        {
            "type": "pyaml.diagnostics.tune_monitor",
            "name": "BETATRON_TUNE",
            "tune_h": "TUNE:X",
            "tune_v": "TUNE:Y",
        },
        {
            "type": "pyaml.tuning_tools.orbit_response_matrix",
            "name": "DEFAULT_ORBIT_RESPONSE_MATRIX",
            "bpm_array_name": "BPM",
            "hcorr_array_name": "HCorr",
            "vcorr_array_name": "VCorr",
            "corrector_delta": 2.0e-6,
        },
        {
            "type": "pyaml.tuning_tools.tune_response_matrix",
            "name": "DEFAULT_TUNE_RESPONSE_MATRIX",
            "quad_array_name": "QForTune",
            "betatron_tune_name": "BETATRON_TUNE",
            "quad_delta": 2.0e-4,
        },
        {
            "type": "pyaml.tuning_tools.chromaticity_response_matrix",
            "name": "DEFAULT_CHROMATICITY_RESPONSE_MATRIX",
            "sextu_array_name": "SForChroma",
            "chromaticity_name": "CHROMATICITY_MONITOR",
            "sextu_delta": 5.0e-3,
        },
        {
            "type": "pyaml.tuning_tools.chromaticity_monitor",
            "name": "CHROMATICITY_MONITOR",
            "betatron_tune_name": "BETATRON_TUNE",
            "rf_plant_name": "DEFAULT_RF_PLANT",
            "n_step": 7,
            "fit_order": 2,
        },
    ]
    cells = range(1, CELLS + 1)
    return {
        "type": "pyaml.accelerator",
        "facility": "Test Ring",
        "machine": "sr",
        "energy": ENERGY,
        "simulators": [{"type": "pyaml.lattice.simulator", "name": "design", "lattice": LATTICE}],
        "arrays": [
            {"type": "pyaml.arrays.bpm", "name": "BPM", "elements": ["BPM*"]},
            {"type": "pyaml.arrays.magnet", "name": "HCorr", "elements": ["HC*"]},
            {"type": "pyaml.arrays.magnet", "name": "VCorr", "elements": ["VC*"]},
            {
                "type": "pyaml.arrays.magnet",
                "name": "QForTune",
                "elements": [f"Q{f}{c}" for c in cells for f in "FD"],
            },
            {
                "type": "pyaml.arrays.magnet",
                "name": "SForChroma",
                "elements": [f"S{f}{c}" for c in cells for f in "FD"],
            },
        ],
        "devices": devices,
    }


def device(configuration: dict[str, Any], name: str) -> dict[str, Any]:
    """The device section named ``name``."""
    return next(d for d in configuration["devices"] if d.get("name") == name)


def changed(**changes: Any) -> dict[str, Any]:
    """:func:`ring` with top-level keys replaced."""
    configuration = copy.deepcopy(ring())
    configuration.update(changes)
    return configuration


def write_configuration(directory: Path, configuration: dict[str, Any]) -> Path:
    """Write ``configuration`` and the ring's lattice; the configuration's path."""
    import at
    import yaml

    directory.mkdir(parents=True, exist_ok=True)
    at.save_json(_lattice(), directory / LATTICE)
    path = directory / "configuration.yaml"
    path.write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
    return path
