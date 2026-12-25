"""What waits on the V2 authorization server, for the pages of this terminal.

A program that writes through the V2 write broker needs an authorization, which a person
gives on the authorization server's own page. This terminal shows what waits there and links
to that page. It holds nothing that could allow a write.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from osprey.utils.sensitive_env import is_sensitive
from osprey_connectors.v2.http import HttpService, TokenLogin
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.write_watch import WriteState, WriteWatcher

logger = logging.getLogger(__name__)

#: Tells the open pages to read again.
WRITE_WATCH_FRAME = "write_watch"

#: Where ``config.yml`` says which server it is, as an ``HttpService``.
SETTINGS_KEY = "control_system.authorization_server"

#: How long to wait before asking a server again that gave no answer.
RETRY_S = 3.0

#: How long a person waits to hear whether a stop took.
STOP_DEADLINE_S = 15.0


class WriteWatch:
    """The authorization server's present state, or why it is not known.

    ``state`` is ``None`` when *settings* is, so there is no such server. Settings that cannot
    be used are a reason like any other: the terminal works without this server.
    """

    def __init__(self, settings: object) -> None:
        self.state: WriteState | Unavailable | None = None
        #: The server's page, once it said where that is. An address outlives the state.
        self.page: str | None = None
        self._watcher: WriteWatcher | None = None
        if settings is None:
            return
        try:
            self._watcher = _watcher(settings)
            self.state = Unavailable(reason="not asked yet")
        except ValueError as e:
            why = _without_input(e)
            logger.error("%s cannot be used: %s", SETTINGS_KEY, why)
            self.state = Unavailable(reason=f"{SETTINGS_KEY} cannot be used: {why}")

    async def follow(self, tell: Callable[[dict[str, Any]], None]) -> None:
        """Keep ``state`` present and *tell* the pages of every change, until cancelled."""
        if self._watcher is None:
            return
        try:
            while True:
                seen = self.state if isinstance(self.state, WriteState) else None
                state = await self._watcher.watch(seen)
                if isinstance(state, WriteState):
                    self.page = state.page
                if state != self.state:
                    self.state = state
                    tell({"type": WRITE_WATCH_FRAME})
                if isinstance(state, Unavailable):
                    await asyncio.sleep(RETRY_S)
        except Exception:
            logger.exception("Stopped following the authorization server")
        finally:
            # Nobody asks any more, so what was last heard is not the present state.
            self.state = Unavailable(reason="this terminal stopped asking")
            tell({"type": WRITE_WATCH_FRAME})

    async def stop(self, login: str) -> Unavailable | None:
        """Stop all writes for *login*. Only ``None`` says that they are stopped."""
        if self._watcher is None:
            why = self.state.reason if isinstance(self.state, Unavailable) else "there is no server"
            return Unavailable(reason=why)
        return await self._watcher.stop(login, deadline=STOP_DEADLINE_S)


def _watcher(settings: object) -> WriteWatcher:
    service = HttpService.model_validate(settings)
    if not isinstance(service.auth, TokenLogin):
        raise ValueError("auth must name the watch token's variable, as token_env")
    if not is_sensitive(service.auth.token_env):
        raise ValueError(
            "auth.token_env must end in _WATCH_TOKEN: such a variable is kept from the agent"
        )
    return WriteWatcher(service)


def _without_input(error: ValueError) -> str:
    """What is wrong, without the settings themselves, which may hold a secret by mistake."""
    if not isinstance(error, ValidationError):
        return str(error)
    return "; ".join(
        f"{'.'.join(map(str, each['loc']))}: {each['msg']}".lstrip(": ")
        for each in error.errors(include_input=False, include_url=False)
    )
