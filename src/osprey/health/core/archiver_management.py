"""Core ``archiver_management`` health category.

Asks the EPICS Archiver Appliance's management interface how its instances are
doing, **only when the deployment names that interface**: the archiver is
``epics_archiver`` and ``archiver.settings.management_url`` is set. Any other
deployment contributes no rows.

One row, ``archiver_management``, from one request (``getInstanceMetrics``,
which the appliance answers from memory):

* ``ok`` when every instance reports ``Working``; the value names each instance
  with its status and how many of its channels it is connected to.
* ``warning`` when an instance reports another status, when the interface does
  not answer within the deadline, cannot be reached or refuses the login, or
  when its reply is not the expected one. The message carries the reason.

The row says whether the appliance is running, which the retrieval address
answering does not: the two are separate servlets and may sit on separate
ports. How many channels are disconnected is reported and never graded; a
machine that is off disconnects most of them. Whether samples still arrive is
the ``archiver_freshness`` probe's question.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from osprey.health.models import CheckResult, Status

if TYPE_CHECKING:
    from osprey.health.core import CategoryCallable
    from osprey.health.runtime import HealthRuntime

CATEGORY = "archiver_management"

#: Seconds the one request may take.
TIMEOUT_S = 5.0

#: The status of an instance that records.
_WORKING = "Working"

_MANAGEMENT_SETTING = "management_url"


def archiver_management(
    config: Mapping[str, Any] | None = None,
    context: HealthRuntime | None = None,  # noqa: ARG001 - health category factory signature
) -> CategoryCallable:
    """Build the ``archiver_management`` category callable.

    Args:
        config: Parsed config mapping (``None`` when config is unavailable). Read
            for the ``archiver`` section.
        context: Health runtime. Unused; the connector is built inside the call
            and disconnected before it returns.

    Returns:
        A no-argument async callable returning the category's check results.
    """

    async def _run() -> list[CheckResult]:
        section = _appliance_section(config)
        if section is None:
            return []
        return [await _probe(section)]

    return _run


def _appliance_section(config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The ``archiver`` section when it names an appliance's management interface."""
    from osprey_connectors.types import (
        EPICS_ARCHIVER,
        resolve_archiver_settings,
        resolve_archiver_type,
    )

    section = config.get("archiver") if isinstance(config, Mapping) else None
    if not isinstance(section, dict) or resolve_archiver_type(section) != EPICS_ARCHIVER:
        return None
    try:
        settings = resolve_archiver_settings(section)
    except ValueError:
        # The build refuses this block; the configuration it names is not this row's to report.
        return None
    return section if settings.get(_MANAGEMENT_SETTING) else None


async def _probe(section: dict[str, Any]) -> CheckResult:
    from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

    register_builtin_connectors()
    try:
        connector = await ConnectorFactory.create_archiver_connector(section)
    except Exception as exc:  # a block the connector refuses is the row's reason
        return _warn(f"the archiver connector could not be built: {exc}")
    try:
        ask = getattr(connector, "instance_status", None)
        if ask is None:
            return CheckResult(
                CATEGORY,
                CATEGORY,
                Status.SKIP,
                "management interface: the installed osprey-connectors cannot ask it",
            )
        instances = await ask(timeout=TIMEOUT_S)
    except TimeoutError:
        return _warn(f"the management interface did not answer within {TIMEOUT_S:g} s")
    except Exception as exc:  # unreachable, refused login, unexpected reply
        return _warn(str(exc))
    finally:
        await connector.disconnect()
    words = "; ".join(_words(instance) for instance in instances)
    if any(instance.get("status") != _WORKING for instance in instances):
        return _warn(words)
    return CheckResult(
        CATEGORY, CATEGORY, Status.OK, f"management interface: {words}", value=words, probed=True
    )


def _words(instance: Mapping[str, object]) -> str:
    name = instance.get("instance") or "appliance"
    status = instance.get("status") or "no status"
    channels, connected = instance.get("channels"), instance.get("connected")
    if channels is None or connected is None:
        return f"{name} {status}"
    return f"{name} {status}, connected to {connected} of {channels} channels"


def _warn(reason: str) -> CheckResult:
    return CheckResult(
        CATEGORY,
        CATEGORY,
        Status.WARNING,
        f"management interface: {reason}",
        details="The address is `archiver.settings.management_url`.",
        probed=True,
    )
