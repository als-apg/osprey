"""A limit alarm in each wire's own codes.

The served simulator reports the alarm of a value under its seed's
``alarm_limits`` on Channel Access as an EPICS (status, severity) pair and on
PVAccess as a normative-type alarm; the names and severities come from
:func:`osprey_connectors.simulation.alarms.limit_alarm`.
"""

from __future__ import annotations

import pytest

from osprey.services.virtual_accelerator.serving.alarm_codes import ca_alarm, pva_alarm
from osprey_connectors.simulation.alarms import LimitAlarm, limit_alarm

LIMITS = {"warning": [-1.0, 1.0], "alarm": [-2.0, 2.0]}


@pytest.mark.parametrize(
    ("value", "ca", "pva"),
    [
        (0.0, (0, 0), (0, 0, "")),
        (2.5, (3, 2), (2, 1, "HIHI")),
        (1.5, (4, 1), (1, 1, "HIGH")),
        (-2.5, (5, 2), (2, 1, "LOLO")),
        (-1.5, (6, 1), (1, 1, "LOW")),
        (float("nan"), (17, 3), (3, 6, "UDF")),
    ],
)
def test_each_limit_alarm_has_its_code_on_both_wires(
    value: float, ca: tuple[int, int], pva: tuple[int, int, str]
) -> None:
    alarm = limit_alarm(LIMITS, value)

    assert ca_alarm(alarm) == ca
    assert pva_alarm(alarm) == pva


def test_an_alarm_name_no_wire_knows_is_refused() -> None:
    with pytest.raises(KeyError):
        ca_alarm(LimitAlarm("STATE", 1))
