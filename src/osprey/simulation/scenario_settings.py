"""The check of a scenario's overrides of the settings that rehearse a failure.

A pyat model refuses a ``shot_fault`` or a ``delivery_delay`` it does not take,
at a write and when it is built. A scenario's value is part of that build, so a
bad one would fail the whole model once the scenario is active. The facility
description holds an override to its channel's type and limits and knows no
signal of an engine; the framework supplies this check to the build through its
``extra_checks`` keyword, so the build stops on such a value instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from osprey_facility.errors import FacilityBuildError
    from osprey_facility.validate import Validated

__all__ = ["check_scenario_settings", "scenario_setting_errors"]


def check_scenario_settings(validated: Validated) -> list[FacilityBuildError]:
    """Check every scenario's overrides of the settings that rehearse a failure.

    Args:
        validated: What the build's stages produced; its document is set.

    Returns:
        One ``value-invalid`` per refused value, in scenario and address order.
    """
    from osprey_facility.validate import need

    return scenario_setting_errors(need(validated.document))


def scenario_setting_errors(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """The overrides of a document's scenarios that a pyat setting does not take.

    An override that is no number is left to the description's own check.

    Args:
        document: The combined document.

    Returns:
        One ``value-invalid`` per refused value.
    """
    from osprey.simulation.engines.pyat_turn_settings import check_held
    from osprey_facility import source_tree
    from osprey_facility.errors import FacilityBuildError

    signals = _rehearsal_signals(document)
    errors: list[FacilityBuildError] = []
    for scenario in document.get("scenarios") or []:
        name = str(scenario.get("name"))
        overrides = scenario.get("overrides") or {}
        for address in sorted(signals.keys() & overrides.keys()):
            value = overrides[address]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            try:
                check_held(signals[address], value)
            except ValueError as refusal:
                file = source_tree.keyed_file("scenarios", name)
                errors.append(
                    FacilityBuildError(
                        "value-invalid",
                        name,
                        [file],
                        f"write a value the setting takes, or remove `overrides.{address}`",
                        record_kind="scenario",
                        detail=f"`overrides.{address}`: {refusal}",
                    )
                )
    return errors


def _rehearsal_signals(document: Mapping[str, Any]) -> dict[str, str]:
    """Each address that sets a rehearsal of a pyat model -> its signal, further addresses included."""
    from osprey.simulation.engines.pyat_turn_settings import (
        DELIVERY_DELAY,
        SHOT_FAULT,
        signal_of,
    )

    signals: dict[str, str] = {}
    for model in document.get("models") or []:
        if model.get("engine") != "pyat":
            continue
        for record in model.get("wiring") or []:
            signal = signal_of(record)
            if signal not in (SHOT_FAULT, DELIVERY_DELAY):
                continue
            for entry in record.get("inputs") or []:
                for address in (entry["address"], *(entry.get("also") or ())):
                    signals[str(address)] = signal
    return signals
