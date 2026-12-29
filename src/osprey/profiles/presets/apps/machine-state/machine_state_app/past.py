"""The values of the real machine at a past moment, read from the Archiver Appliance.

The appliance is the one the deployment's ``archiver`` section configures. No other
archive can be asked what many channels were at one moment. Where there is none, past
moments are not available and say why, and the machine now can still be read and saved.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from datetime import datetime, timedelta

from pydantic import ValidationError

from osprey_connectors.config import get_config_value
from osprey_connectors.connection import Login, read_connection_settings
from osprey_connectors.types import (
    EPICS_ARCHIVER,
    NO_ARCHIVER,
    archiver_settings_key,
    resolve_archiver_settings,
    resolve_archiver_type,
)
from osprey_connectors.v2.archive import Archive, NoValue, Sample
from osprey_connectors.v2.archiver_appliance import ArchiverAppliance
from osprey_connectors.v2.http import HttpService, PasswordLogin, TokenLogin
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.workspace import resolve_config_path

from .shapes import Availability, Cell

logger = logging.getLogger(__name__)

#: The whole read: every request to the archive.
DEADLINE_S = 25.0
#: How old a value may be at the moment asked for. A setting can stand for months.
LOOKBACK = timedelta(days=366)
#: Where an appliance serves its reads, unless a proxy in front of it renames the path.
_RETRIEVAL_PATH = "/retrieval"


class PastReadError(Exception):
    """The past moment was not read, and why. No value came of it."""


class PastReader:
    """Reads channels at a past moment from the archive this deployment configures.

    Building one reads the configuration, the login's variable and the CA file, and
    contacts nothing. It does not fail: ``availability`` says what is wrong.
    """

    def __init__(self) -> None:
        self._archive: Archive | None = None
        #: Whether past moments can be read here.
        self.availability = Availability(available=True)
        try:
            self._archive = _deployment_archive()
        except Exception as exc:  # whatever is wrong with the configuration is the reason
            self.availability = Availability(
                available=False,
                reason=f"Past moments are not available here: {_one_line(exc)}",
            )

    async def read(self, channels: Iterable[str], at: datetime) -> dict[str, Cell]:
        """The cell of each of *channels* at the moment *at*, by address.

        A channel the archive does not hold is ``not_archived``, and one it gave no value
        for from the :data:`LOOKBACK` before *at* is ``no_value_then``. Where the archive
        did not say which, it is ``archive_unclear``. Not-a-number and an array are
        ``not_a_value``.

        Raises:
            PastReadError: Past moments are not available here, or the archive did not
                answer, or not for any channel, within :data:`DEADLINE_S`.
        """
        if self._archive is None:
            raise PastReadError(self.availability.reason)
        addresses = list(dict.fromkeys(channels))
        try:
            answers = await self._archive.values_at(
                addresses, at, lookback=LOOKBACK, deadline=DEADLINE_S
            )
        except ValueError as exc:  # an address no archive can be asked for
            raise PastReadError(f"The archive could not be read: {exc}") from exc
        if isinstance(answers, Unavailable):
            raise PastReadError(f"The archive could not be read: {answers.reason}")

        unclear = {
            address: answer.reason
            for address, answer in answers.items()
            if isinstance(answer, Unavailable)
        }
        if unclear:
            logger.warning(
                "The archive is unclear about %d of %d channels: %s",
                len(unclear),
                len(addresses),
                unclear,
            )
            if len(unclear) == len(addresses):
                reason = next(iter(unclear.values()))
                raise PastReadError(
                    f"The archive answered for none of the {len(addresses)} channels: {reason}"
                )
        return {address: _cell(answers[address]) for address in addresses}


def _deployment_archive() -> Archive:
    """The appliance of this deployment's configuration.

    Raises:
        ValueError: It configures none, or one that cannot be asked.
    """
    section = get_config_value("archiver", None, str(resolve_config_path()))
    selected = resolve_archiver_type(section)
    if section is None or selected == NO_ARCHIVER:
        raise ValueError("this deployment has no archiver")
    if selected != EPICS_ARCHIVER:
        raise ValueError(
            f"the archiver is {selected}, and only {EPICS_ARCHIVER} can be read at one moment"
        )

    where = archiver_settings_key(section)
    block = resolve_archiver_settings(section)
    settings = read_connection_settings(block, where=where)
    if settings.url is None:
        raise ValueError(f"`{where}.url` is not set, so the archiver has no address")
    path = block.get("retrieval_path") or _RETRIEVAL_PATH
    if not isinstance(path, str):
        raise ValueError(f"`{where}.retrieval_path` must be a string")
    try:
        service = HttpService(
            url=f"{settings.url.rstrip('/')}/{path.strip('/')}",
            auth=_auth(settings.login),
            ca_bundle=settings.ca_bundle,
        )
    except ValidationError as exc:
        # Its own text is several lines and quotes what was written.
        first = exc.errors()[0]
        field = ".".join(map(str, first["loc"]))
        raise ValueError(
            f"`{where}`: {field}: {first['msg'].removeprefix('Value error, ')}"
        ) from exc
    return ArchiverAppliance(service)


def _auth(login: Login | None) -> TokenLogin | PasswordLogin | None:
    if login is None:
        return None
    if login.kind == "token":
        return TokenLogin.model_validate({"token_env": login.token_env})
    return PasswordLogin.model_validate(
        {"username": login.username, "password_env": login.password_env}
    )


def _one_line(exc: Exception) -> str:
    return " ".join(str(exc).split()) or type(exc).__name__


def _cell(answer: Sample | NoValue | Unavailable | None) -> Cell:
    """What the archive answered for one channel. An enum is its option's index."""
    if answer is None:
        return Cell(missing="not_archived")
    if isinstance(answer, NoValue):
        return Cell(missing="no_value_then")
    if isinstance(answer, Unavailable):
        return Cell(missing="archive_unclear")
    value = answer.value
    if isinstance(value, tuple) or (isinstance(value, float) and not math.isfinite(value)):
        return Cell(missing="not_a_value", at=answer.at, severity=answer.severity)
    return Cell(value=value, at=answer.at, severity=answer.severity)
