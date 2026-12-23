"""Both alarm tools say what a latched record means.

A latched record whose condition has cleared still carries the severity it
latched at and stays in alarm until someone acknowledges it. Without that line
a model reads ``status: NO_ALARM`` beside ``latched: true`` as "not in alarm".
"""

from __future__ import annotations

import pytest

from osprey.mcp_server.channel_directory.tools import active_alarms, alarm_state


@pytest.mark.parametrize(
    "tool", [alarm_state.alarm_state, active_alarms.active_alarms], ids=lambda t: t.__name__
)
def test_the_docstring_says_a_latched_alarm_stays_in_alarm_until_acknowledged(tool) -> None:
    doc = " ".join((tool.__doc__ or "").split())
    assert "latched" in doc
    assert "until it is acknowledged" in doc
