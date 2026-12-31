"""The values of the real machine now, read through OSPREY's connector.

The connector runs in a child process that serves the target ``live`` and refuses every
write. The child takes its gateway from that target's own configuration and drops any
Channel Access variable of this process, which can name the server of another machine.
"""

from __future__ import annotations

import asyncio
import logging
import math
import numbers
from collections.abc import Iterable

from osprey_connectors.config import get_config_value
from osprey_connectors.control_system import ChannelValue
from osprey_connectors.errors import ConnectorUnavailableError
from osprey_connectors.ipc import READONLY, ConnectorHostPool
from osprey_connectors.types import TARGET_LIVE
from osprey_connectors.workspace import resolve_config_path

from .shapes import Cell

logger = logging.getLogger(__name__)

#: The whole read: the start of the child and every channel.
DEADLINE_S = 25.0
# A child that starts as slowly as it may, and then stops answering, is found out and
# stopped within the deadline: 12 + 9 + 2 + 1.
_START_TIMEOUT_S = 12.0
#: The longest one channel is waited for. The connector's own ``timeout_s`` ends it sooner.
_CHANNEL_TIMEOUT_S = 9.0
_PING_TIMEOUT_S = 2.0
_STOP_GRACE_S = 1.0


class LiveReadError(Exception):
    """The real machine was not read, and why. No value came of it."""


class LiveReader:
    """Reads channels of the real machine this deployment configures.

    One object serves the whole process, on one event loop. The first read starts the
    child, and the read after a child was lost starts another.
    """

    def __init__(self) -> None:
        self._pool: ConnectorHostPool | None = None

    async def read(self, channels: Iterable[str]) -> dict[str, Cell]:
        """The cell of each of *channels*, by address, all read at once.

        A channel that fails or is too slow is ``no_answer``, and one that answers with
        not-a-number or an array is ``not_a_value``.

        Raises:
            LiveReadError: The connector did not start or was lost, no channel answered,
                or the read did not end within :data:`DEADLINE_S`.
        """
        addresses = list(dict.fromkeys(channels))
        try:
            async with asyncio.timeout(DEADLINE_S):
                return await self._read(addresses)
        except TimeoutError as exc:
            raise LiveReadError(
                f"The real machine could not be read within {DEADLINE_S:g} s."
            ) from exc

    async def close(self) -> None:
        """Stop the child. The reader cannot be used afterwards."""
        if self._pool is not None:
            await self._pool.close()

    async def _read(self, addresses: list[str]) -> dict[str, Cell]:
        try:
            if self._pool is None:
                self._pool = _deployment_pool()
            connector = await self._pool.connector(TARGET_LIVE, execution_mode=READONLY)
        except Exception as exc:  # whatever kept the connector from starting is the reason
            raise LiveReadError(f"The real machine could not be read: {exc}") from exc

        answers = await asyncio.gather(
            *(connector.read_channel(address) for address in addresses), return_exceptions=True
        )
        for answer in answers:
            # Before any other failure: a lost connector says nothing about its channels.
            if isinstance(answer, ConnectorUnavailableError):
                raise LiveReadError(f"The real machine could not be read: {answer}") from answer

        failed = {
            address: answer
            for address, answer in zip(addresses, answers, strict=True)
            if isinstance(answer, BaseException)
        }
        if failed:
            logger.warning(
                "%d of %d channels could not be read: %s", len(failed), len(addresses), failed
            )
        cells = {
            address: Cell(missing="no_answer")
            if isinstance(answer, BaseException)
            else _cell(answer)
            for address, answer in zip(addresses, answers, strict=True)
        }
        if cells and all(cell.missing == "no_answer" for cell in cells.values()):
            reason = next(iter(failed.values()), "they reported no value")
            raise LiveReadError(f"None of the {len(cells)} channels answered: {reason}")
        return cells


def _deployment_pool() -> ConnectorHostPool:
    """The pool over this deployment's configuration, whose one child is ``live``'s."""
    path = str(resolve_config_path())
    section = get_config_value("control_system", {}, path)
    if not isinstance(section, dict):
        raise ValueError("control_system in the configuration is not a section")
    return ConnectorHostPool(
        section,
        # The child reads its settings from the same file as this section.
        config_file=path,
        start_timeout_s=_START_TIMEOUT_S,
        call_deadline_s=_CHANNEL_TIMEOUT_S,
        ping_timeout_s=_PING_TIMEOUT_S,
        terminate_grace_s=_STOP_GRACE_S,
    )


def _cell(answer: ChannelValue) -> Cell:
    """What the channel answered: an enum as its option's index, a switch as 0 or 1."""
    value = answer.value
    if value is None:
        return Cell(missing="no_answer")
    at, severity = answer.timestamp, answer.metadata.alarm_severity
    if isinstance(value, numbers.Integral):
        value = int(value)
    elif isinstance(value, numbers.Real) and math.isfinite(value):
        value = float(value)
    elif not isinstance(value, str):
        return Cell(missing="not_a_value", at=at, severity=severity)
    return Cell(value=value, label=answer.metadata.enum_label, at=at, severity=severity)
