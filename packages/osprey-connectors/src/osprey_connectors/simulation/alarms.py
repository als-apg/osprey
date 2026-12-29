"""The alarm a simulated reading is in, from its seed's ``alarm_limits``.

A seed states ``alarm_limits`` as ``{warning: [low, high], alarm: [low, high]}``,
either band and either side optional. :func:`limit_alarm` holds one value
against them the way an EPICS analog record does: at or beyond an ``alarm``
side the reading is in MAJOR alarm (``LOLO`` or ``HIHI``), at or beyond a
``warning`` side in MINOR alarm (``LOW`` or ``HIGH``), else in no alarm. The
severity is a function of the value alone, so whoever serves a value applies
the rule to that value and no other.

The names and severities are the ones a control system reports and
:class:`~osprey_connectors.control_system._base.ChannelMetadata` carries:
``alarm_status`` the name, ``alarm_severity`` 0 healthy, 1 minor, 2 major,
3 invalid.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from osprey_connectors.simulation.records import AlarmLimitsRecord

__all__ = ["LimitAlarm", "limit_alarm"]


class LimitAlarm(NamedTuple):
    """The alarm of one reading: its name and its severity."""

    status: str
    severity: int


_NO_ALARM = LimitAlarm("NO_ALARM", 0)
_LOW = LimitAlarm("LOW", 1)
_HIGH = LimitAlarm("HIGH", 1)
_LOLO = LimitAlarm("LOLO", 2)
_HIHI = LimitAlarm("HIHI", 2)
_UDF = LimitAlarm("UDF", 3)


def limit_alarm(limits: AlarmLimitsRecord, value: object) -> LimitAlarm:
    """The alarm ``value`` is in under ``limits``.

    Args:
        limits: A seed's ``alarm_limits``.
        value: The value a read returned.

    Returns:
        ``HIHI`` or ``LOLO`` (2) at or beyond an ``alarm`` side, ``HIGH`` or
        ``LOW`` (1) at or beyond a ``warning`` side, ``NO_ALARM`` (0) inside
        both, and ``UDF`` (3) for a value that is no number. A null or absent
        side raises no alarm.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or math.isnan(value):
        return _UDF
    reading = float(value)
    alarm_low, alarm_high = limits.get("alarm") or (None, None)
    warning_low, warning_high = limits.get("warning") or (None, None)
    if alarm_high is not None and reading >= alarm_high:
        return _HIHI
    if alarm_low is not None and reading <= alarm_low:
        return _LOLO
    if warning_high is not None and reading >= warning_high:
        return _HIGH
    if warning_low is not None and reading <= warning_low:
        return _LOW
    return _NO_ALARM
