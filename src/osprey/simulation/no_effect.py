"""What the active scenarios state that has no effect on this deployment, and why.

The simulator view accepts scenario content the deployment cannot act on and
marks it: an error on a model the render does not serve carries ``inactive``
under its model in ``errors`` (see :mod:`osprey.facility.views.simulator`).
:func:`without_effect` reads these off the view's scenarios for one active set,
and :meth:`NoEffect.line` says each by where the scenario file states it.
``osprey sim apply``, ``sim status`` and ``sim list`` print these lines, so all
three say the same thing about one set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from osprey_connectors.simulation.view import INACTIVE_NOT_SIMULATED

__all__ = ["LISTED_AT_MOST", "NoEffect", "without_effect"]

#: The most locations a line lists; past it the line counts them.
LISTED_AT_MOST = 3


@dataclass(frozen=True)
class NoEffect:
    """Errors one scenario states on one model that have no effect here, and why.

    Attributes:
        scenario: The scenario that states it.
        model: The model they belong to.
        reason: Why they have no effect, as the view states it (``model not simulated``).
        stated: Where they were stated, sorted, each location as
            ``<block>.<id>`` (``elements.<place>.<element>``).
    """

    scenario: str
    model: str
    reason: str
    stated: tuple[str, ...]

    def line(self) -> str:
        """One line: the scenario, what has no effect, why, and where when that is short."""
        count = len(self.stated)
        subject = f"errors at {count} location{'' if count == 1 else 's'} have"
        why = self.reason
        if self.reason == INACTIVE_NOT_SIMULATED:
            why = f"model {self.model} not simulated"
        line = f"{self.scenario}: {subject} no effect ({why})"
        if count <= LISTED_AT_MOST:
            line += ": " + ", ".join(self.stated)
        return line


def without_effect(
    scenarios: Mapping[str, Mapping[str, Any]], active: Sequence[str]
) -> tuple[NoEffect, ...]:
    """What each active scenario states that has no effect, in the set's order.

    Args:
        scenarios: The view's scenarios by name.
        active: The active set; a name the view does not list states nothing.

    Returns:
        One item per scenario and model, a scenario's models sorted.
    """
    items: list[NoEffect] = []
    for name in active:
        scenario = scenarios.get(name) or {}
        for model, record in sorted((scenario.get("errors") or {}).items()):
            if record.get("inactive"):
                items.append(
                    NoEffect(
                        scenario=str(name),
                        model=str(model),
                        reason=str(record["inactive"]),
                        stated=tuple(sorted(str(s) for s in record.get("stated") or ())),
                    )
                )
    return tuple(items)
