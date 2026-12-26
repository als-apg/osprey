"""What the deployment's channel limits say about an environment, on one control target.

The limits are the connectors' own answer
(:func:`osprey_connectors.v2.limits.limits_verdicts`), read from the service's
configuration and the limits file at every call. This module adds the
environment's side: which of its channels limits apply to, and which of its knobs
they refuse. A range is compared and never changed, and nothing here raises over a
limit, so an environment with a refused knob can still be listed and read.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping

from osprey_connectors.v2.limits import LimitsVerdict, limits_verdicts
from osprey_optimizer.models.protocols import (
    ObservableMetadata,
    PVObservable,
    ReducedObservable,
    VariableMetadata,
)

logger = logging.getLogger(__name__)

__all__ = [
    "channel_limits",
    "channel_states",
    "limits_refusals",
    "range_refusals",
]


def channel_limits(channels: Iterable[str], *, target: str) -> dict[str, LimitsVerdict]:
    """What a write to each of *channels* on *target* is held to, by the address given.

    A configuration that cannot be loaded makes every channel ``unreadable``.
    """
    from osprey_connectors.config import default_config_path, load_config

    config: object = None
    try:
        config = load_config()
    except Exception as exc:  # whatever is wrong with it, no limit can be told from it
        logger.warning(
            "The configuration cannot be loaded, so no channel limits are known: %s", exc
        )
    # Known once a configuration is loaded; without one no path is looked at.
    config_path = default_config_path() or ""
    return limits_verdicts(channels, target=target, config=config, config_path=config_path)


def channel_states(
    variables: Mapping[str, VariableMetadata],
    observables: Mapping[str, ObservableMetadata],
    *,
    target: str,
) -> dict[str, LimitsVerdict | None]:
    """The state on *target* of every channel an environment names.

    A knob's setpoint has its verdict. A channel the environment only reads, a
    readback or a measurement, has ``None``: limits do not apply to it.
    """
    states: dict[str, LimitsVerdict | None] = {}
    states.update(channel_limits([v.setpoint_pv for v in variables.values()], target=target))
    for variable in variables.values():
        states.setdefault(variable.readback_pv, None)
    for observable in observables.values():
        if isinstance(observable, PVObservable):
            states.setdefault(observable.readback_pv, None)
        elif isinstance(observable, ReducedObservable):
            for channel in observable.channels:
                states.setdefault(channel, None)
    return states


def range_refusals(
    variables: Mapping[str, VariableMetadata], limits: Mapping[str, LimitsVerdict]
) -> list[str]:
    """Why the known limits refuse the range of a knob, a sentence per knob refused.

    A range that goes beyond a limit the file states is refused, and so is a
    knob on a writable channel listed without a finite low or high limit: the
    write approval refuses such a channel, a largest step alone included, so a
    run on it could never write. A knob no write goes to is not refused here:
    its range may still be stated and kept.

    Args:
        variables: The knobs to judge.
        limits: The verdict on each knob's setpoint (:func:`channel_limits`).
    """
    refusals: list[str] = []
    for name, knob in variables.items():
        verdict = limits[knob.setpoint_pv]
        if _bounded(verdict):
            if _inside(knob, verdict):
                continue
            refusals.append(
                f"knob {name!r}: its range {knob.min_value} to {knob.max_value} goes beyond "
                f"the limits of {knob.setpoint_pv}, {_in_words(verdict)}"
            )
        elif verdict.writable:
            refusals.append(
                f"knob {name!r}: the limits file lists {knob.setpoint_pv} without a low or "
                "high limit, so it cannot be a knob"
            )
    return refusals


def limits_refusals(knobs: Mapping[str, VariableMetadata], *, target: str) -> list[str]:
    """Why the channel limits on *target* refuse a run that writes *knobs*, a sentence per
    reason: :func:`range_refusals`, and every knob no write goes to on this target.

    The limits are read at every call; empty when every knob may be written over
    its whole range.
    """
    limits = channel_limits([knob.setpoint_pv for knob in knobs.values()], target=target)
    return range_refusals(knobs, limits) + [
        f"knob {name!r}: {knob.setpoint_pv} cannot be written: {verdict.reason}"
        for name, knob in knobs.items()
        if (verdict := limits[knob.setpoint_pv]).reason is not None
    ]


def _bounded(verdict: LimitsVerdict) -> bool:
    """Whether the entry states a finite low or high limit, as the write approval asks."""
    return any(limit is not None and math.isfinite(limit) for limit in (verdict.low, verdict.high))


def _inside(knob: VariableMetadata, verdict: LimitsVerdict) -> bool:
    return (verdict.low is None or verdict.low <= knob.min_value) and (
        verdict.high is None or knob.max_value <= verdict.high
    )


def _in_words(verdict: LimitsVerdict) -> str:
    if verdict.low is None:
        return f"at most {verdict.high}"
    if verdict.high is None:
        return f"at least {verdict.low}"
    return f"{verdict.low} to {verdict.high}"
