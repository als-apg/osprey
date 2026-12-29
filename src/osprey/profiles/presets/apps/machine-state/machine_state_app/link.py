"""The address of a comparison in the Channels tab."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import quote

from machine_state_app.shapes import GROUPS, Group, check_side

_VIEW = "/panel/channel-finder/#/machine-state"
#: What ``encodeURIComponent`` leaves as it is and ``quote`` would not: the page
#: spells the same address.
_UNRESERVED = "!*'()"


def comparison_link(
    a: str, b: str, *, systems: Sequence[str] = (), show: Group | None = None
) -> str:
    """The link that opens the comparison of *a* with *b*.

    Args:
        a: One side: ``now``, ``reference``, ``state:<id>`` or ``at:<ISO time with zone>``.
        b: The other side.
        systems: The systems compared; none is the whole list.
        show: The group of rows the page opens.

    Raises:
        ValueError: *a* or *b* names no side, or *show* no group.
    """
    if show is not None and show not in GROUPS:
        raise ValueError(f"{show!r} is not a group of rows; the groups are: {', '.join(GROUPS)}")
    parts = [("a", check_side(a)), ("b", check_side(b))]
    parts += [("system", system) for system in systems]
    if show is not None:
        parts.append(("show", show))
    query = "&".join(f"{key}={quote(value, safe=_UNRESERVED)}" for key, value in parts)
    return f"{_VIEW}?{query}"
