"""What the active scenarios state that has no effect on this deployment, and why.

The simulator view accepts scenario content the deployment cannot act on and
marks it: an error on a model the render does not serve carries ``inactive``
under its model in ``errors``, and a channel fault on such a model's channel is
listed apart under ``inactive_channel_faults`` (see
:mod:`osprey.facility.views.simulator`). :func:`without_effect` reads both off
the view's scenarios for one active set, and :meth:`NoEffect.line` says each in
the words of the scenario file: errors by where they were stated, channel
faults by word and count. ``osprey sim apply``, ``sim status`` and ``sim list``
print these lines, so all three say the same thing about one set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = ["INACTIVE_NOT_SIMULATED", "LISTED_AT_MOST", "NoEffect", "without_effect"]

#: The most locations a line lists; past it the line counts them.
LISTED_AT_MOST = 3

#: The reason the view gives for content on a model the render does not serve.
INACTIVE_NOT_SIMULATED = "model not simulated"


@dataclass(frozen=True)
class NoEffect:
    """Content one scenario states that has no effect here, and why.

    Attributes:
        scenario: The scenario that states it.
        kind: ``errors`` or ``channel_faults``, the scenario block it is stated under.
        model: The model it belongs to; ``None`` when the view does not say.
        reason: Why it has no effect, as the view states it (``model not simulated``).
        stated: Where it was stated, sorted: for errors each location as
            ``<block>.<id>`` (``elements.<place>.<element>``), for channel faults
            each address.
        fault: The channel fault word; ``None`` for errors.
    """

    scenario: str
    kind: Literal["errors", "channel_faults"]
    model: str | None
    reason: str
    stated: tuple[str, ...]
    fault: str | None = None

    def line(self) -> str:
        """One line: the scenario, what has no effect, why, and where when that is short."""
        count = len(self.stated)
        if self.kind == "errors":
            subject = f"errors at {count} location{'' if count == 1 else 's'} have"
        else:
            noun = "channel fault has" if count == 1 else "channel faults have"
            subject = f"{count} {self.fault} {noun}"
        why = self.reason
        if self.reason == INACTIVE_NOT_SIMULATED and self.model:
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
        A scenario's errors first, one item per model, then its channel faults,
        one item per model and word, each sorted.
    """
    items: list[NoEffect] = []
    for name in active:
        scenario = scenarios.get(name) or {}
        for model, record in sorted((scenario.get("errors") or {}).items()):
            if record.get("inactive"):
                items.append(
                    NoEffect(
                        scenario=str(name),
                        kind="errors",
                        model=str(model),
                        reason=str(record["inactive"]),
                        stated=tuple(sorted(str(s) for s in record.get("stated") or ())),
                    )
                )
        grouped: dict[tuple[str, str, str], list[str]] = {}
        for address, record in (scenario.get("inactive_channel_faults") or {}).items():
            key = (str(record.get("model") or ""), str(record["fault"]), str(record["inactive"]))
            grouped.setdefault(key, []).append(str(address))
        for (model, word, reason), addresses in sorted(grouped.items()):
            items.append(
                NoEffect(
                    scenario=str(name),
                    kind="channel_faults",
                    model=model or None,
                    reason=reason,
                    stated=tuple(sorted(addresses)),
                    fault=word,
                )
            )
    return tuple(items)
