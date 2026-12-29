"""A small facility with two measured models, and its pyAML view written in memory.

The tree and its two extensions ship with the application SDK's test support
(:mod:`osprey.apps.sdk.testing`); this module names them where OSPREY's own
tests import them, beside the in-memory builders those tests use.
:func:`write_view` builds a tree in memory and writes its pyAML view.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from osprey import repo_layout
from osprey.apps.sdk.testing import (
    LINE_GROUPS,
    SR_GROUPS,
    measured_tree,
    with_correctors,
    with_rf,
    write_tree,
)
from osprey_connectors.simulation.engines import record_addresses
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS

__all__ = [
    "LINE_GROUPS",
    "SR_GROUPS",
    "built_document",
    "measured_tree",
    "view_inputs",
    "with_correctors",
    "with_rf",
    "with_written_input",
    "write_view",
]


def with_written_input(tree: dict[str, Any]) -> dict[str, Any]:
    """``tree`` with ``QD:TRIM`` on SR's ``SR/QD``: a written input its supply sums.

    The record of ``QD:SP`` names it as a further input and states ``QD:SP``
    as its setpoint, the one that sets the magnet.
    """
    tree["records/channels.yaml"].append(
        {"id": "QD:TRIM", "role": "setpoint", "on": {"device": "SR/QD"}}
    )
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    (strength,) = [entry for entry in sr["wiring"] if "QD:SP" in record_addresses(entry)]
    strength["inputs"].append({"address": "QD:TRIM"})
    strength["setpoint"] = "QD:SP"
    return tree


def built_document(root: Path, tree: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    """Write ``tree`` under ``root/facility`` and build its facility file in memory."""
    from osprey_facility.build import build_facility

    facility = write_tree(root / repo_layout.entry("facility").path, copy.deepcopy(dict(tree)))
    return build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS), facility


def view_inputs(root: Path, tree: Mapping[str, Any], served: list[str] | None = None) -> Any:
    """The view inputs of a render serving ``served`` (every model when ``None``)."""
    from osprey.facility.views import ViewInputs
    from osprey_facility.simulated_models import resolve_simulated

    document, facility = built_document(root, tree)
    config: dict[str, Any] = {} if served is None else {"simulation": {"models": served}}
    return ViewInputs(
        records=FacilityRecords(document),
        rendered_config=config,
        facility_dir=facility,
        simulated=resolve_simulated(config, FacilityRecords(document)),
    )


def write_view(
    root: Path, tree: Mapping[str, Any], served: list[str] | None = None
) -> tuple[Path, list[Path]]:
    """Build ``tree`` and write its pyAML view under ``root/render/data/pyaml``.

    Returns:
        The view's directory and the files written.
    """
    from osprey.facility.views.pyaml import write_pyaml_view

    inputs = view_inputs(root, tree, served)
    directory = root / "render" / "data" / "pyaml"
    return directory, write_pyaml_view(directory, inputs)
