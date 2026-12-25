"""How the event-investigation test names the morning it reports."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from tests.e2e.claude_code.test_instruction_behaviour import (
    FACILITY_TIMEZONE,
    _last_local_clock,
    _morning_of,
)


def test_the_reported_morning_is_named_for_the_day_it_fell_on():
    """Before 03:00 the last 03:00 was yesterday's, and the report says so."""
    zone = ZoneInfo(FACILITY_TIMEZONE)
    early = datetime(2026, 12, 25, 2, 5, tzinfo=zone)
    late = datetime(2026, 12, 25, 14, 0, tzinfo=zone)

    assert _last_local_clock(3, early) == datetime(2026, 12, 24, 3, tzinfo=zone)
    assert _morning_of(_last_local_clock(3, early), early) == "yesterday morning"
    assert _last_local_clock(3, late) == datetime(2026, 12, 25, 3, tzinfo=zone)
    assert _morning_of(_last_local_clock(3, late), late) == "this morning"
