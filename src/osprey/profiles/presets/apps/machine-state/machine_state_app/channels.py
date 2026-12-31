"""The facility's machine state list: which channels a state holds, and what they are called.

The list and the facts of its channels are in the deployment's facility file, which a
running container never sees change: a new facility comes with a new container.
"""

from __future__ import annotations

from osprey.apps.sdk import machine_state_channels

from .compare import ListedChannel
from .shapes import ListEntry


def read_list() -> tuple[ListedChannel, ...]:
    """The list in the facility's order; empty when the facility has none.

    Read it once, when the application starts: the facility file is large.

    Raises:
        ValueError: The facility file is missing or not one this OSPREY reads. The
            message says to rebuild.
    """
    return tuple(
        ListedChannel(
            entry=ListEntry.model_validate(entry),
            name=channel.get("label"),
            unit=channel.get("unit"),
        )
        for entry, channel in machine_state_channels()
    )
