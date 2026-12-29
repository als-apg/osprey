"""A limit alarm in the codes each wire carries.

The alarm of a value under its seed's ``alarm_limits`` is a name and a
severity (:class:`~osprey_connectors.simulation.alarms.LimitAlarm`).
:func:`ca_alarm` gives the pair Channel Access carries, the EPICS alarm
status and severity; :func:`pva_alarm` gives the PVAccess alarm, whose status
is the coarse class a limit alarm falls in and whose message is the name.

Nothing here imports the serving runtime, so the codes are tested in process.
"""

from __future__ import annotations

from osprey_connectors.simulation.alarms import LimitAlarm

__all__ = ["ca_alarm", "pva_alarm"]

#: EPICS alarm status, by the name a limit alarm has.
_CA_STATUS = {"NO_ALARM": 0, "HIHI": 3, "HIGH": 4, "LOLO": 5, "LOW": 6, "UDF": 17}
#: Normative-type alarm status: none, device (a limit alarm), undefined.
_PVA_STATUS = {"NO_ALARM": 0, "HIHI": 1, "HIGH": 1, "LOLO": 1, "LOW": 1, "UDF": 6}


def ca_alarm(alarm: LimitAlarm) -> tuple[int, int]:
    """The (status, severity) pair Channel Access carries for ``alarm``."""
    return _CA_STATUS[alarm.status], alarm.severity


def pva_alarm(alarm: LimitAlarm) -> tuple[int, int, str]:
    """The (severity, status, message) of ``alarm`` on PVAccess; no message in no alarm."""
    message = "" if alarm.severity == 0 else alarm.status
    return alarm.severity, _PVA_STATUS[alarm.status], message
