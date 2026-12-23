"""The model runner's configuration, decided from the simulator view alone.

The runner that serves the composite takes the configuration
``Runner.generate_config`` derives from the composite's variables and hands it
to :func:`apply_safety`, which fixes every key a write's safety depends on:

* the five write-path keys of :data:`SAFETY_KEYS` -- every write is its own
  cycle, a refused write is never echoed and raises an alarm on Channel
  Access, an out-of-band write is not clamped -- the composite refuses it, as
  in process -- and the runner claims no control channel of its own;
* each setpoint's ``value_range``, the band the view's limits records give it;
* each float channel's display ``precision``: the view's, when it states one,
  else :data:`FLOAT_PRECISION`, so no float channel is served Channel Access's
  default of none;
* each variable's PV ``mode``, stated explicitly: ``rw`` only for a setpoint
  the view marks writable -- the rule the composite itself declares a
  channel settable by -- and ``ro`` for everything else, the status addresses
  included.

It also refuses a view with a waveform channel whose array -- its declared
length times the bytes of one element on Channel Access,
:data:`CA_ELEMENT_BYTES` of its element type -- exceeds the configuration's
``max_array_bytes``: such a channel would be served truncated, so the runner
fails at start instead.

:func:`server_health_addresses` names every IOC health address of the view, so
the runner can serve a text one on Channel Access as the string record it
stands in for. What each pass reads and publishes is decided by the pass rules
both venues share, :mod:`osprey_connectors.simulation.passes`.

:data:`HEALTH_KEYS` holds the defaults of the runner's health record: how many
consecutive failed publishing passes still count as ``degraded``.

Nothing here imports the serving runtime, so the configuration is decided and
tested in process.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from osprey_connectors.simulation.view import SETPOINT

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.view import SimulatorView

__all__ = [
    "ARRAY_ELEMENT_BYTES",
    "FLOAT_PRECISION",
    "HEALTH_KEYS",
    "SAFETY_KEYS",
    "apply_safety",
    "server_health_addresses",
]

#: The write-path keys every model runner configuration carries.
SAFETY_KEYS: Mapping[str, Any] = {
    "update_rate": 0.0,
    "echo_unconfirmed_writes": False,
    "alarm_on_refused_write": True,
    "clamp_writes": False,
    "control_pvs": False,
}

#: The health keys every model runner configuration carries, at their defaults:
#: more than ``failed_pass_tolerance`` consecutive failed publishing passes
#: fail the runner's health record.
HEALTH_KEYS: Mapping[str, Any] = {"failed_pass_tolerance": 3}

#: The display precision a float channel is served when the view states none:
#: four decimals read a tune to the 1e-4 a tune measurement resolves, and a
#: corrector kick in mrad below a microradian, where none would show either as 0.
FLOAT_PRECISION = 4

#: The bytes of one element of a served waveform of doubles, the element type
#: of a waveform that states none.
ARRAY_ELEMENT_BYTES = 8

#: The bytes of one element of a served waveform on Channel Access, by its
#: element type; ``max_array_bytes`` limits the record. The serving library
#: gives an array the narrowest Channel Access type that holds its elements:
#: ``uint8`` and ``int8`` are ``CHAR``, ``int16`` is ``SHORT``, ``uint16`` and
#: ``int32`` are ``LONG``, and ``uint32``, ``float32`` and ``float64`` are
#: ``DOUBLE``. Channel Access has no unsigned 16-bit or 32-bit type.
CA_ELEMENT_BYTES: Mapping[str, int] = {
    "float64": ARRAY_ELEMENT_BYTES,
    "float32": ARRAY_ELEMENT_BYTES,
    "uint8": 1,
    "int8": 1,
    "uint16": 4,
    "int16": 2,
    "uint32": ARRAY_ELEMENT_BYTES,
    "int32": 4,
}

_FLOAT = "float"
_WAVEFORM = "waveform"


def apply_safety(config: Mapping[str, Any], view: SimulatorView) -> dict[str, Any]:
    """The runner configuration ``config`` with the view's write safety applied.

    Args:
        config: A configuration shaped as ``Runner.generate_config`` returns
            it: ``{description, prefix, max_array_bytes, variables}``, each
            variable ``{name, pv, mode}`` keyed by address. Not modified.
        view: The simulator view; its channels give each address's role,
            writability and band.

    Returns:
        A new configuration: ``config`` with :data:`SAFETY_KEYS` set, every
        variable's ``mode`` stated, each setpoint's ``value_range`` set to
        the view's, and each float channel's ``precision`` set: the view's
        where it states one, else :data:`FLOAT_PRECISION`.

    Raises:
        ValueError: a waveform channel's array, its declared length times
            :data:`CA_ELEMENT_BYTES` of its element type, exceeds
            ``max_array_bytes``.
    """
    safe: dict[str, Any] = copy.deepcopy(dict(config))
    safe.update(SAFETY_KEYS)
    for address, entry in safe["variables"].items():
        try:
            channel = view.channel(address)
        except KeyError:
            entry["mode"] = "ro"
            continue
        is_setpoint = channel.role == SETPOINT
        # A channel is served writable only as a setpoint the view marks writable.
        entry["mode"] = "rw" if is_setpoint and channel.writable else "ro"
        if is_setpoint:
            entry["value_range"] = (
                list(channel.value_range) if channel.value_range is not None else None
            )
        if channel.value_type == _FLOAT:
            entry["precision"] = (
                channel.precision if channel.precision is not None else FLOAT_PRECISION
            )
        elif channel.value_type == _WAVEFORM and channel.shape is not None:
            _check_array_size(address, channel.shape, safe["max_array_bytes"], channel.element_type)
    return safe


def _check_array_size(
    address: str, shape: Iterable[int], limit: int | str, element_type: str | None = None
) -> None:
    """Refuse the waveform at ``address`` when its array exceeds ``limit`` bytes.

    An element type the table does not name is counted as doubles.
    """
    size = math.prod(shape) * CA_ELEMENT_BYTES.get(element_type or "", ARRAY_ELEMENT_BYTES)
    if size > int(limit):
        raise ValueError(
            f"channel {address} is an array of {size} bytes, over the configuration's "
            f"array byte limit of {int(limit)} (max_array_bytes): it would be served "
            "truncated"
        )


def server_health_addresses(view: SimulatorView) -> frozenset[str]:
    """Every IOC health address of the view, across every model.

    Args:
        view: The simulator view; one that lists no ``server_health`` names
            no IOC health address.

    Returns:
        The ``server_health`` addresses the view lists.
    """
    return frozenset(
        address
        for signals in view.server_health_by_model().values()
        for address in signals.values()
    )
