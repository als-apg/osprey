"""Supervision of the connector-host child, and the spawn-then-swap switch.

The controls MCP server owns exactly one connector-host child at a time: one
process, one target, one Channel Access context. Changing the target is
therefore a process lifecycle operation, and this module is the only place that
performs it. :class:`ConnectorHostManager` holds the child, the target of
record, the generation counter, and the :class:`asyncio.Lock` that makes every
one of those a single-writer quantity.

Spawn-then-swap
---------------
A switch never begins by giving up what works. The order is fixed:

1. derive the destination's endpoints and read its ``probe_channel`` — a target
   that cannot be derived, or that names no probe channel, is refused before a
   process is spawned;
2. spawn child **B** and read its post-connect report;
3. **verify** that report against the derivation (:mod:`target_eligibility`);
4. **probe** B: a real read of the destination's ``probe_channel``, in B, over
   the control system B just connected to, bounded by
   ``control_system.target_switch.probe_timeout_s`` (default 5);
5. only then touch child **A**: refuse new work on it, drain it for at most
   ``control_system.target_switch.drain_timeout_s`` (default 5), kill it;
6. take the generation the record's owner minted for this move, publish the
   outcome to this server's report, and swap the active references.

Every failure in steps 1–4 kills B and returns, leaving A exactly as it was:
still active, still serving, still on its own generation. The no-child state is
consequently *not* reachable through a failed switch — it exists only when
child A dies on its own, and :meth:`ConnectorHostManager.has_child` reports it
honestly so the layer above can refuse with a reason rather than pretend.

Generations
-----------
The generation is what pins holders: an executor sandbox or an approved write
that was granted under generation *n* must refuse once its login has moved
past it. It therefore counts **target changes**, not process restarts. A
same-target respawn — :meth:`ConnectorHostManager.respawn_same_target`, and
:meth:`ConnectorHostManager.replace_child`, which recovers a child whose
connector is lost — replaces the process and leaves the generation alone,
because nothing a holder was promised has changed.

This manager does not **mint** generations; it is handed them. One login
runs one target and one generation, recorded in that login's control-context
record, and the process that owns that record is the only writer that may
advance it. Every server of the login then reconciles what it is running to
what the record says (:meth:`ConnectorHostManager.reconcile`) and reports how
far it has got. Two servers incrementing their own counters would give one
login two generation *n+1* s that meant different targets, and a holder pinned
to either of them could not tell which it had been promised.

Reconciling to the record
-------------------------
:meth:`ConnectorHostManager.reconcile` is the one entry point the reconcile
loop uses, and it has four answers:

* **No live child, not asked to launch** — the target and the generation are
  adopted in memory and nothing is published. There is no child whose binding
  could be wrong, and the first launch
  (:meth:`ConnectorHostManager.ensure_started`) then comes up on the adopted
  values and reports *them*, so a fresh server joining a deployment already on
  generation 7 reports 7 rather than minting a 0 nobody asked for.
* **No live child, asked to launch** — the first child comes up on the record's
  target with the record's generation assigned, published like any swap. The
  caller asks for this when the record moved *under* a running server: an
  operator made that move and is watching for the fleet to arrive, and a
  server that adopted silently would have nothing to report.
* **Same target** — the generation is adopted and republished against the child
  already serving it. Nothing is spawned and nothing is retired: a change of
  generation on the target this server is already on is a change of what
  holders are pinned to, not of what is running.
* **A different target** — the ordinary spawn-then-swap, with the record's
  generation *assigned* rather than incremented.

A launch that fails and leaves this server unable to serve the record — the
deployment's first child, or a swap toward a target this deployment is not on —
reports :data:`~osprey.mcp_server.control_system.target_state.SWITCH_FAILED` at
the generation it was reaching for, and keeps that generation. That report is
what refuses this server's writes and its session's launches until it lands
somewhere; a server that silently stayed where it was would go on serving a
target the deployment has moved off.

The launch handshake
--------------------
``init`` and ``spawn_probe`` are *supervisor* methods, not connector methods.
They travel over
:meth:`~osprey_connectors.ipc.ConnectorHostProxy.supervisor_request`, the
same supervisor surface :class:`~osprey_connectors.ipc.ConnectorHostPool`
launches its children through. A child that fails to launch is torn down with
:func:`~osprey_connectors.ipc.kill_host`, and its proxy never reaches a
:class:`_Child`, so nothing can call it.

Attributing a killed child's outstanding requests
-------------------------------------------------
When the drain deadline expires, the requests still in flight on child A have
to fail, and they have to say *why*. The proxy fails them with whatever ended
its read stream, so this module hands it a reader wrapper
(:class:`~osprey_connectors.ipc.AttributedReader`) that can be told the retirement reason before the
kill; the resulting :class:`ConnectionError` then names the switch rather than
an anonymous end-of-pipe.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from osprey.mcp_server.control_system import target_state
from osprey.mcp_server.control_system.target_eligibility import (
    PROBE_CHANNEL_KEY,
    REASON_PROBE_CHANNEL_MISSING,
    REASON_TARGET_UNRESOLVABLE,
    endpoint_is_live_standin,
)
from osprey.utils.seconds import non_negative_seconds, positive_seconds
from osprey_connectors import posture_store
from osprey_connectors.errors import ConnectorUnavailableError
from osprey_connectors.ipc import (
    DEFAULT_CALL_DEADLINE_S,
    ROLE_READ_ONLY,
    ROLE_WRITE_ACCESS,
    AttributedReader,
    ChildUnresponsiveError,
    ConnectorHostProxy,
    Endpoint,
    TargetDerivation,
    Verification,
    connector_block,
    derive_endpoints,
    host_env,
    kill_host,
    raised_by_child,
    spawn_host,
    stop_host,
    verify_host_report,
)
from osprey_connectors.posture_env import is_readonly_run
from osprey_connectors.process import DEFAULT_TERMINATE_GRACE_S, reap_exit_code
from osprey_connectors.recovery import RecoveryAction
from osprey_connectors.types import (
    SIMULATED_TYPES,
    TARGET_LIVE,
    TARGET_STANDIN,
    TARGET_VA,
)
from osprey_connectors.types import baseline_target as types_baseline_target
from osprey_connectors.types import configured_targets as types_configured_targets
from osprey_connectors.types import switch_capable as types_switch_capable
from osprey_connectors.write_target import KIND_BANNERS

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey.mcp_server.control_system.server_context import MCPServerConfig


class RecoveryRecord(TypedDict):
    """One thing the supervisor did about a failure: an ``action`` word and its ``text``.

    The shape a failure's ``recovery`` carries. ``osprey_connectors.errors``
    names it ``RecoveryRecord`` too, but the released connectors floor does
    not carry that name yet; TypedDicts are structural, so this copy and that
    one are the same type to the checker. Import it from there once the floor
    does.
    """

    action: str
    text: str


logger = logging.getLogger("osprey.mcp_server.control_system.connector_host_manager")

__all__ = [
    "DEFAULT_DRAIN_TIMEOUT_S",
    "DEFAULT_PROBE_TIMEOUT_S",
    "DEFAULT_SPAWN_TIMEOUT_S",
    "ConnectorHostManager",
    "NoConnectorHostError",
    "RecoveryRecord",
    "SwitchError",
    "baseline_target",
    "reset_target_state",
    "switch_capable",
    "target_display_metadata",
]

# -- Facts this module imports rather than restates -------------------------
#
# ``host_env`` scrubs the ``EPICS_ENV_PREFIXES`` families from what a child is
# handed. The child scrubs again on its own first line; this parent-side pass
# is the defense-in-depth half of that one rule, and a rule spelled in two
# places is a rule its two halves can come to disagree about.
#
# ``SIMULATED_TYPES`` names the connector types that serve a machine nobody
# has to be careful around. It labels the state file's per-target display
# metadata, and a type added to the connector package but forgotten in a local
# copy would put "Live" on a simulator's row.

#: ``control_system.target_switch.drain_timeout_s`` and its default.
DRAIN_TIMEOUT_KEY = "drain_timeout_s"
DEFAULT_DRAIN_TIMEOUT_S = 5.0

#: ``control_system.target_switch.probe_timeout_s`` and its default: the bound
#: on the readiness probe run against a freshly spawned child. The deployment
#: owns it beside the drain timeout, because how long a first read through a
#: gateway takes is a fact of the facility's network.
PROBE_TIMEOUT_KEY = "probe_timeout_s"
DEFAULT_PROBE_TIMEOUT_S = 5.0

#: Bound on "process started and answered its init frame". Generous, because it
#: covers a cold import of a control-system client library.
DEFAULT_SPAWN_TIMEOUT_S = 30.0

# -- switch stages and machine-readable reasons -----------------------------

STAGE_TARGET = "target"
STAGE_PROBE_CHANNEL = "probe_channel"
STAGE_SPAWN = "spawn"
STAGE_VERIFY = "verify"
STAGE_PROBE = "probe"

REASON_SPAWN_FAILED = "spawn_failed"
REASON_VERIFICATION_FAILED = "verification_failed"
REASON_PROBE_FAILED = "probe_failed"
#: Not a switch stage: the state a session is in when its child has died.
REASON_NO_CHILD = "no_connector_host"

#: The operator-facing name each display branch defaults to — one word per
#: machine a target can reach, not per target name, because that is what the
#: name describes: the facility's machine, its stand-in, and the simulator. A
#: ``live`` target with no connector configured is still the live machine (the
#: "not set up" nuance is the reader's to render, never the name's to carry).
#: A deployment renames any of them per target via
#: ``control_system.target_display_names``; these words are what a config that
#: says nothing gets.
_DISPLAY_NAME_DEFAULTS = {
    "machine": "Live",
    "standin": "Rehearsal",
    "va": "Simulator",
}


class SwitchError(RuntimeError):
    """A switch that did not happen, and the stage it stopped at.

    Structured rather than prose because two different layers consume it: the
    ``control_target_set`` tool renders ``detail`` to the agent, and the roster
    matches ``reason`` against the eligibility reasons so the two never disagree
    about why a target is unusable.
    """

    def __init__(
        self,
        target: str,
        stage: str,
        reason: str,
        detail: str,
        *,
        verification: Verification | None = None,
        gateway: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.target = target
        self.stage = stage
        self.reason = reason
        self.detail = detail
        self.verification = verification
        #: ``{"role", "host", "port"}`` of the gateway a failed probe ran
        #: through. Both roles usually share a hostname and differ only by
        #: port, so a refusal that named only the probe channel would read as
        #: "the control system is down" when one gateway beside a healthy one
        #: is unserved.
        self.gateway = gateway

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "target": self.target,
            "stage": self.stage,
            "reason": self.reason,
            "detail": self.detail,
        }
        if self.verification is not None:
            payload["verification"] = self.verification.as_dict()
        if self.gateway is not None:
            payload["gateway"] = self.gateway
        return payload


class NoConnectorHostError(ConnectorUnavailableError):
    """No connector host was alive to serve a control-system operation.

    Reachable only by a child dying outside a switch — a failed switch leaves
    the previous child serving. The call that finds the child dead is refused
    with it (FR-1), and :meth:`ConnectorHostManager.serving_proxy` has already
    started one fresh child on the same target by then: ``recovery`` names
    that restart (``child_replaced``), or its refusal (``respawn_refused``),
    and the next call is served by the fresh child.
    """

    def __init__(
        self,
        target: str,
        generation: int,
        detail: str | None = None,
        *,
        recovery: tuple[RecoveryRecord, ...] = (),
    ) -> None:
        self.target = target
        self.generation = generation
        self.detail = detail or (
            f"No connector-host child is serving target {target!r} (generation {generation}): "
            "the process that held this deployment's control-system connection exited."
        )
        super().__init__(self.detail, recovery=recovery)

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "generation": self.generation,
            "reason": REASON_NO_CHILD,
            "detail": self.detail,
        }


async def _launch_request(
    target: str,
    process: Any,
    proxy: ConnectorHostProxy,
    method: str,
    kwargs: dict[str, Any],
    timeout: float,
    stage: str,
    grace_s: float,
) -> Any:
    """One launch-handshake request to a starting child, its failures as :class:`SwitchError`.

    The request travels over the proxy's supervisor surface, which adds its own
    grace to *timeout*. A closed pipe means the child is exiting: its status is
    reaped, for up to *grace_s*, before anything signals it, so the refusal
    names the exit code the child chose. Anything the child did not raise and
    the pipe did not end propagates unchanged.
    """
    reason = REASON_PROBE_FAILED if stage == STAGE_PROBE else REASON_SPAWN_FAILED

    def failure(what: str) -> SwitchError:
        return SwitchError(
            target,
            stage,
            reason,
            f"The connector-host child for target {target!r} {what}.",
        )

    try:
        return await proxy.supervisor_request(method, kwargs, timeout)
    except ChildUnresponsiveError as exc:
        raise failure(f"did not answer {method!r} within {timeout}s") from exc
    except Exception as exc:
        if isinstance(exc, ConnectionError) and not raised_by_child(exc):
            returncode = await reap_exit_code(process, grace_s)
            raise failure(
                f"closed its output stream while answering {method!r} "
                f"(exit code {returncode}): {exc}"
            ) from exc
        if raised_by_child(exc):
            raise failure(f"failed {method!r}: {exc}") from exc
        raise


@dataclass(frozen=True)
class _Derived:
    """A destination's derivation and the posture it was taken under.

    That posture is what the child will select its gateway on, and what its
    post-connect report is held to.
    """

    derivation: TargetDerivation
    readonly_run: bool
    writes_enabled: bool


class _WritesMoved(Exception):
    """A candidate reported the other posture because the verdict moved under it."""


@dataclass
class _Child:
    """One live connector-host child and everything the parent holds about it."""

    target: str
    connector_type: str
    probe_channel: str
    process: Any
    proxy: ConnectorHostProxy
    reader: AttributedReader
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def pid(self) -> int:
        return int(self.process.pid)

    def is_alive(self) -> bool:
        return self.process.returncode is None

    def reported_role(self) -> str | None:
        """The gateway role the child said it connected on, or ``None``.

        A connector with no gateways to select between reports no role, and a
        report is trusted here because it was verified against the parent's
        derivation before the child was adopted. Anything but a non-empty
        string is "no role", never a role spelled oddly.
        """
        reported = self.report.get("selected_role")
        return reported if isinstance(reported, str) and reported else None


# ---------------------------------------------------------------------------
# Config-derived facts
# ---------------------------------------------------------------------------


def _control_system_section(config: Any) -> Any:
    """The ``control_system:`` section of a rendered config, or ``None``.

    The module's one door onto the config: every config-derived fact below is a
    question about this section, and a caller may hand in anything the config
    layer produced, including nothing at all.
    """
    return config.get("control_system") if isinstance(config, dict) else None


def baseline_target(config: Any) -> str:
    """The target this deployment's own config selects.

    The whole-config spelling of :func:`osprey_connectors.types.baseline_target`,
    for callers holding a rendered config rather than a ``control_system:``
    section.
    """
    return types_baseline_target(_control_system_section(config))


def configured_targets(config: Any) -> list[str]:
    """The targets a session on this deployment can be pointed at.

    The whole-config spelling of :func:`osprey_connectors.types.configured_targets`.
    """
    return list(types_configured_targets(_control_system_section(config)))


def switch_capable(config: Any) -> bool:
    """Whether this deployment gives a session more than one runtime target: a
    deployment that configures at least two targets.

    The predicate itself lives in :func:`osprey_connectors.types.switch_capable`,
    beside the target resolution it is built from, so that the runtime and the
    build cannot answer it differently. This is the whole-config spelling of it,
    for callers holding a rendered config rather than a ``control_system:``
    section; it is what decides where the controls server's tools get their
    connector from.
    """
    return types_switch_capable(_control_system_section(config))


def _connector_block(config: Any, connector_type: str) -> dict[str, Any]:
    """The ``control_system.connector.<type>`` block, as a mapping.

    The traversal is eligibility's — one module reads the connector table — and
    the coercion is this module's: readers here want a mapping to ``.get()``
    from, not the distinction between an absent block and a malformed one.
    """
    block = connector_block(config, connector_type)
    return block if isinstance(block, dict) else {}


def _endpoint_text(endpoint: Endpoint | None) -> str:
    """The ``host:port`` string the state file's ``endpoint`` slot carries.

    Empty when there is no row to name: the slot is always written, so a
    target whose gateway cannot be derived is described as ``""`` rather
    than omitted.
    """
    return f"{endpoint.host}:{endpoint.port}" if endpoint is not None else ""


def _writes_allowed(section: Any, target: str) -> bool:
    """Whether the write verdict allows a write to *target*, launch pin honoured.

    :func:`osprey_connectors.posture_store.write_verdict`'s ``.allowed`` over
    the ``control_system:`` section: the run mode, the write tier, the target,
    the owner, the login's switch for that machine and the launch pin. It is
    the verdict the child's own write guard takes over the same record — the
    child inherits this process's environment, so it names the same owner and
    the same agent-data root — and therefore the posture it selects its
    gateway on.
    """
    return posture_store.write_verdict(section, target).allowed


def _display_writes(config: Any, target: str, write_allowed: Mapping[str, bool] | None) -> bool:
    """Whether the endpoint rendered for *target* should be the write one.

    The injected mapping wins where it holds an answer for *target*; a miss, a
    ``None`` value or no mapping at all falls back to the write verdict for
    *target* (:func:`_writes_allowed`), the same answer the switch derives
    under and the child selects its gateway on.

    Injection exists because the one caller that already knows the session's
    posture computes it before it renders, and a second record read there could
    answer a question the caller has already answered differently.

    Args:
        config: The full rendered config mapping.
        target: The session control target being described.
        write_allowed: Per-target write verdict ``allowed``, or ``None``.

    Returns:
        ``True`` when the write verdict allows writes to *target* under the
        posture that applies to this rendering.
    """
    if write_allowed is not None:
        override = write_allowed.get(target)
        if override is not None:
            return bool(override)
    return _writes_allowed(_control_system_section(config), target)


def target_display_metadata(
    config: Any,
    *,
    write_allowed: Mapping[str, bool] | None = None,
    config_path: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-target display metadata for the state file's single writer.

    Rendered once, here, by the writer, under the session's effective posture:
    readers (the prompt hook, the roster, the approval banner, the web badge)
    render the identity line straight from the state file and never re-derive
    it, so this is the only place the three targets get described.

    Each entry carries ``label``, ``display_name``, ``endpoint``,
    ``selected_role``, ``real_machine``, ``probe_channel`` and ``machine_kind``
    (``real``/``rehearsal``/``simulator``, see :func:`_machine_kind`) — the
    destination's probe channel travels with the metadata so a describer can
    name it without opening ``config.yml``.

    Identity and posture are derived separately, and only the endpoint moves.
    ``label``, ``display_name``, ``real_machine`` and the rehearsal words come
    from the deployment ceiling, so turning a machine's switch
    off never renames the machine an operator is standing in front of.
    ``endpoint`` and ``selected_role`` come from a second derivation under the
    write verdict for that target, so a session whose switch is off is told the
    read gateway it is actually talking to rather than the write gateway the
    deployment's tier would permit.

    One entry per name in :data:`~osprey.mcp_server.control_system.target_state.TARGET_NAMES`,
    walked from that tuple rather than from a list spelled again here: the
    state file has a slot per target, this is its single writer, and a target
    described in one place and missing from the other is a reader rendering an
    empty identity line for a target an operator can select.

    Args:
        config: The full rendered config mapping (``config.yml`` as loaded).
        write_allowed: Per-target write verdict ``allowed`` to render under.
            A caller that has already resolved the verdicts passes them
            so the rendering and the enforcement cannot disagree; a target the
            mapping does not answer for falls back to the write verdict for
            it.
        config_path: The project config the child reads, which an unset
            virtual-accelerator gateway port is filled from; ``None`` reads
            ``CONFIG_FILE``, else ``./config.yml``.

    Returns:
        One entry per target name. Every entry carries every key: a target
        whose endpoints cannot be derived is described with an empty
        ``endpoint`` and an empty ``selected_role`` rather than omitted.
    """
    metadata: dict[str, dict[str, Any]] = {}
    for target in target_state.TARGET_NAMES:
        try:
            # The ceiling derivation, and the only one identity is read from.
            ceiling = derive_endpoints(config, target, config_path=config_path)
        except ValueError:
            # A deployment that has never named its real machine still needs a
            # slot: "unknown" is a truthful rendering, an absent key is not.
            metadata[target] = {
                "label": _label(target, None),
                "display_name": _display_name(config, target),
                "endpoint": "",
                "selected_role": "",
                "real_machine": False,
                "probe_channel": "",
                "machine_kind": _machine_kind(target),
            }
            continue
        block = _connector_block(config, ceiling.connector_type)
        # Asked of the ceiling endpoint, so the rehearsal words cannot move under a
        # narrowing: a deployment whose two gateway rows sit on different ports
        # would otherwise be a stand-in with writes armed and the real machine
        # without them.
        standin = _is_live_standin(config, target, ceiling.selected_endpoint())
        selected = derive_endpoints(
            config,
            target,
            writes_enabled=_display_writes(config, target, write_allowed),
            config_path=config_path,
        )
        metadata[target] = {
            "label": _label(target, ceiling.connector_type, standin=standin),
            "display_name": _display_name(config, target, standin=standin),
            "endpoint": _endpoint_text(selected.selected_endpoint()),
            "selected_role": selected.selected_role,
            # True for the stand-in as well as the facility's machine, and the
            # question is the connector type alone rather than which target
            # asked: a stand-in is a real-machine posture, so every strict
            # limit, approval prompt and banner hardware gets, it gets. Only
            # the name on the label moves.
            "real_machine": ceiling.connector_type not in SIMULATED_TYPES,
            "probe_channel": str(block.get(PROBE_CHANNEL_KEY) or ""),
            "machine_kind": _machine_kind(target, standin=standin),
        }
    return metadata


def _is_live_standin(config: Any, target: str, endpoint: Any) -> bool:
    """Whether *endpoint* is this deployment's stand-in container.

    Derived here because here is where every other display fact is derived:
    this function is the state file's single writer, and its readers — the
    prompt hook, the roster, the approval banner, the web badge — render the
    label they are handed and never ask the config again. Two derivations of
    "is this the real machine" can disagree, and a disagreement about *that*
    is an operator being told they are somewhere they are not.

    The predicate itself is
    :func:`~osprey.mcp_server.control_system.target_eligibility.endpoint_is_live_standin`
    over :func:`osprey_connectors.standin.live_standin_active`, shared with the
    archiver's enablement gate and the build derivation that points the gateways
    at the stand-in in the first place. An SSH tunnel is the case it must not
    claim: forwarding a real gateway to ``localhost:5064`` is loopback and
    nothing more, so the port conjunct fails and the label stays the real
    machine's — which is the truth, because the operator is one hop from
    hardware.

    Asked of the CEILING endpoint rather than of the one a narrowed session
    lands on. The rehearsal words are an identity fact, and identity does not move
    when a session gives up writes: a deployment whose two gateway rows sit on
    different ports would otherwise be a stand-in while writes are armed and
    the facility's own machine once they are not.

    Asked of the live family — ``live`` and ``standin``, the two targets that
    dial a Channel Access gateway. ``va`` is not asked at all: the simulator is
    described by its own branch, and a sandbox that happened to be configured
    on the stand-in's port is still a simulator. Membership in the family is
    not the same as carrying the rehearsal words, which is :func:`_label`'s to
    decide and is the ``standin`` target's alone — see there.
    """
    if target not in (TARGET_LIVE, TARGET_STANDIN):
        return False
    return endpoint_is_live_standin(config, endpoint)


def _label(target: str, connector_type: str | None, *, standin: bool = False) -> str:
    """The published label for *target*: the identity line every reader renders.

    The C-WORDS banner of the target's machine kind
    (:data:`osprey_connectors.write_target.KIND_BANNERS`), read off
    :func:`_machine_kind` and nothing else, so the label and the published kind
    cannot describe different machines: the roster, the prompt hook's identity
    line and a connector tool's error text all name the real machine "Real
    machine — writes move hardware", this deployment's stand-in "Rehearsal —
    nothing moves" and the simulator "Simulator — nothing moves". A real-machine
    target no connector is configured for says so after its banner.

    The rehearsal words belong to the ``standin`` target alone, and only while
    its endpoint really is the stand-in container this deployment stood up (the
    two conjuncts of :func:`_machine_kind`). A ``standin`` whose endpoint fails
    the predicate is labelled the real machine — never "nothing moves" — and
    refused by the eligibility gate, and ``live`` never carries the rehearsal
    words at all: renaming the facility's machine on the strength of an
    endpoint that merely looks like the stand-in's (a facility gateway forwarded
    to loopback on that port) is the direction this stack must never fail in:
    telling an operator nothing moves when hardware does.
    """
    words = KIND_BANNERS[_machine_kind(target, standin=standin)]
    if connector_type is None and target != TARGET_VA:
        return f"{words} (not configured)"
    return words


def _machine_kind(target: str, *, standin: bool = False) -> str:
    """The kind of machine *target* is, published for every reader (C-KIND).

    :func:`_label` is this kind's banner, so the label and the kind cannot
    describe different machines: ``standin`` is
    ``rehearsal`` only when its endpoint really is this deployment's stand-in
    container, and otherwise ``real``. ``va`` is the simulator; ``live`` is
    always the real machine. Readers take this from the report through
    :func:`osprey_connectors.types.published_machine_kind` and never derive it.
    """
    if target == TARGET_VA:
        return "simulator"
    return "rehearsal" if (target == TARGET_STANDIN and standin) else "real"


def _display_name(config: Any, target: str, *, standin: bool = False) -> str:
    """The operator-facing name for *target*: configured, or the branch default.

    Walks the same branches as :func:`_label`, from the same target and
    stand-in inputs, so the two names cannot describe different machines — the
    label is the identity line's truth, this is the word an operator reads on
    the chip. A non-empty
    ``control_system.target_display_names.<target>`` string wins verbatim
    (stripped); empty or absent falls to :data:`_DISPLAY_NAME_DEFAULTS`. The
    override is per target name rather than per branch on purpose: the operator
    names the thing they select, and the derivation still decides what that
    thing defaults to.
    """
    section = _control_system_section(config)
    configured = section.get("target_display_names") if isinstance(section, dict) else None
    override = configured.get(target) if isinstance(configured, dict) else None
    if isinstance(override, str) and override.strip():
        return override.strip()
    if target == TARGET_VA:
        return _DISPLAY_NAME_DEFAULTS["va"]
    if target == TARGET_STANDIN and standin:
        return _DISPLAY_NAME_DEFAULTS["standin"]
    return _DISPLAY_NAME_DEFAULTS["machine"]


# ---------------------------------------------------------------------------
# Start-up report
# ---------------------------------------------------------------------------


def reset_target_state(
    config: Any,
    *,
    targets_meta: dict[str, Any] | None = None,
) -> None:
    """Write this server's report at start.

    Called once at server start, before anything can switch: this server's
    report is written fresh, because nothing a predecessor at this PID
    published describes this process.

    **No target is published here.** What the deployment is on lives in the
    control-context record, and a baseline written as this server's
    ``applied_target`` would tell every reader a child had already landed on a
    target this process has not launched one for. The report's binding stays
    null until :meth:`ConnectorHostManager._publish` says a child answered.
    """
    target_state.write_server_record(
        target_display_metadata(config) if targets_meta is None else targets_meta,
    )


# ---------------------------------------------------------------------------
# The manager
# ---------------------------------------------------------------------------


class ConnectorHostManager:
    """The connector-host child's supervisor: one child, one target, one lock.

    Args:
        config: The server's parsed configuration. The whole rendered mapping
            is used for derivation and the ``control_system`` section travels
            to the child verbatim, so parent and child cannot disagree about
            what was configured.
        drain_timeout_s: Overrides ``control_system.target_switch.drain_timeout_s``.
        probe_timeout_s: Overrides ``control_system.target_switch.probe_timeout_s``.
        spawn_timeout_s: Bound on "spawned and answered its init frame".
        python_executable: Interpreter used for the child; defaults to this one.
    """

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        drain_timeout_s: float | None = None,
        probe_timeout_s: float | None = None,
        spawn_timeout_s: float = DEFAULT_SPAWN_TIMEOUT_S,
        terminate_grace_s: float = DEFAULT_TERMINATE_GRACE_S,
        python_executable: str | None = None,
    ) -> None:
        self._config = config
        self._lock = asyncio.Lock()
        self._child: _Child | None = None
        self._baseline = baseline_target(config.raw)
        #: The target of record. It survives the death of a child: a session on
        #: 'va' whose child died is still a session on 'va', and saying
        #: otherwise would be inventing a switch nobody made.
        self._target = self._baseline
        self._generation = 0
        self._started = False
        #: The targets block as last rendered, or ``None`` before the first
        #: render. Identity depends on a posture that moves under a running
        #: session, so this is a cache of the last answer rather than a
        #: constant computed at start.
        self._display: dict[str, dict[str, Any]] | None = None
        self._drain_override = drain_timeout_s
        self._probe_override = probe_timeout_s
        self._spawn_timeout_s = spawn_timeout_s
        self._terminate_grace_s = terminate_grace_s
        self._python = python_executable or sys.executable

    # -- accessors ---------------------------------------------------------

    @property
    def baseline(self) -> str:
        """The deployment's own baseline target."""
        return self._baseline

    def is_started(self) -> bool:
        """Whether a child has ever been started by this manager."""
        return self._started

    def has_child(self) -> bool:
        """Whether a connector host is alive right now.

        ``False`` on a started manager is the no-child state: child A died
        outside a switch. It is reported rather than papered over — the layer
        above refuses control-system work with that as the reason.
        """
        return self._live_child() is not None

    def active_target(self) -> str:
        """The target of record, alive child or not."""
        return self._target

    def active_generation(self) -> int:
        """The generation, which counts target changes and not respawns."""
        return self._generation

    def active_binding(self) -> tuple[str, int]:
        """``(target, generation)`` — what a write binds itself to."""
        return self._target, self._generation

    def active_proxy(self) -> ConnectorHostProxy | None:
        """The live child's connector-shaped handle, or ``None`` if there is none."""
        child = self._live_child()
        return child.proxy if child is not None else None

    def status(self) -> dict[str, Any]:
        """Everything the roster needs about the running host, in one mapping."""
        child = self._live_child()
        return {
            "target": self._target,
            "generation": self._generation,
            "baseline_target": self._baseline,
            "started": self._started,
            "child_alive": child is not None,
            "child_pid": child.pid if child is not None else None,
            "connector_type": child.connector_type if child is not None else None,
            "probe_channel": child.probe_channel if child is not None else None,
            "selected_role": child.report.get("selected_role") if child is not None else None,
            "drain_timeout_s": self._drain_timeout(),
        }

    def applying_bound_s(self) -> float:
        """How long a swap this server is running may legitimately take.

        The deadline a reader needs and cannot compute. The spawn, probe and
        drain timeouts are this process's, read from its own configuration, and
        every other process — a kernel, a sibling server, the terminal — sees
        only the report; so the publisher of an ``applying`` block computes the
        bound and writes it into ``expires_at``, and readers compare their own
        clock to that. Exposed here because the reconcile loop publishes that
        block and the timeouts live behind this object.
        """
        return target_state.applying_bound_s(
            spawn_timeout_s=self._spawn_timeout_s,
            probe_timeout_s=self._probe_timeout(),
            drain_timeout_s=self._drain_timeout(),
        )

    def _live_child(self) -> _Child | None:
        child = self._child
        if child is None:
            return None
        if not child.is_alive():
            logger.warning(
                "Connector-host child %s for target %r exited (%s) outside a switch; "
                "the session has no connector host",
                child.pid,
                child.target,
                child.process.returncode,
            )
            self._child = None
            return None
        return child

    # -- display metadata --------------------------------------------------

    def _render_display(self) -> dict[str, dict[str, Any]]:
        """The targets block as this session would have it described right now.

        :func:`target_display_metadata` renders every slot from config under
        this process's own effective posture. The ACTIVE slot then takes a
        second opinion it alone is entitled to: its target is being served by a
        child that has already reported which gateway role it connected on, and
        that report was verified against the parent's derivation before the
        child was adopted. Rendering the active slot from the report rather
        than from a fresh derivation is what stops the block from leading or
        lagging the process an operator's reads actually go through — a landing
        that fell back to the read gateway is described as ``read_only`` while
        a re-derivation would still say ``write_access``.

        Nothing else is overridden. A child that reports no role at all (a
        connector with no gateways to select between), a target whose endpoints
        cannot be derived, and every non-active slot are left exactly as
        rendered.

        Returns:
            One entry per target name, in the shape
            :func:`~osprey.mcp_server.control_system.target_state.publish_targets`
            takes.
        """
        config_file = self._config_file()
        metadata = target_display_metadata(self._config.raw, config_path=config_file)
        child = self._live_child()
        if child is None:
            return metadata
        reported = child.reported_role()
        slot = metadata.get(self._target)
        if slot is None or reported is None:
            return metadata
        try:
            endpoints = derive_endpoints(
                self._config.raw, self._target, config_path=config_file
            ).endpoints
        except ValueError:
            # The slot is already the "not configured" rendering; a role
            # without an endpoint to put beside it would say less, not more.
            return metadata
        slot["selected_role"] = reported
        slot["endpoint"] = _endpoint_text(endpoints.get(reported))
        return metadata

    def display_metadata(self) -> dict[str, dict[str, Any]]:
        """The targets block this server last rendered, rendering it if needed.

        Reads only. The refusal describers reach identity through here while
        building an error, and writing the state file as a side effect of
        explaining a failure would make a bad moment worse. :meth:`reset_state`
        seeds the cache at start and :meth:`publish_display` replaces it; a
        caller that somehow arrives before either gets a fresh render rather
        than an empty identity line.
        """
        if self._display is None:
            self._display = self._render_display()
        return self._display

    def publish_display(self) -> bool:
        """Re-render the targets block and republish it. Never raises.

        The block is where every reader outside this process gets target
        identity, and identity depends on a posture that moves under a running
        session: an operator narrows the session to read-only, the child is
        replaced by one on the read gateway, and readers rendering the block
        verbatim would go on naming the write gateway. Readers are not what
        fixes that — by contract they render what they are handed — so the
        single writer restates its own opinion here.

        Fail-soft in both halves, for the reason :meth:`_publish` is: the swap
        has already happened by the time this runs. A render that raises and a
        file that cannot be written are both logged and left, and neither turns
        a switch that succeeded into an exception saying it failed.

        Returns:
            ``True`` when the record was updated; ``False`` when it was not —
            no record to update, an unwritable file, or a render that raised.
        """
        try:
            rendered = self._render_display()
            self._display = rendered
            if target_state.publish_targets(rendered):
                return True
            logger.warning(
                "No target-state record to republish the display metadata for target %r "
                "(generation %s) into; the server did not reset its state file at start",
                self._target,
                self._generation,
            )
        except Exception as exc:
            logger.error(
                "The display metadata for target %r (generation %s) could not be "
                "republished: %s. Readers outside this server keep rendering the endpoint "
                "the last successful publication named",
                self._target,
                self._generation,
                exc,
            )
        return False

    # -- lifecycle ---------------------------------------------------------

    def reset_state(self) -> None:
        """Write this server's report at start.

        Synchronous on purpose: it runs during server start, before the event
        loop that will own the children exists.

        The targets block written here is rendered through
        :meth:`display_metadata`, so the copy on disk and the copy this manager
        will hand a describer are the same one from the first moment. Rendering
        it twice — once for the file, once on the first refusal — is how the
        two would drift apart.
        """
        reset_target_state(self._config.raw, targets_meta=self.display_metadata())

    async def start(self, target: str | None = None) -> dict[str, Any]:
        """Bring up the first connector host, on *target* or on the baseline."""
        async with self._lock:
            wanted = self._target if target is None else target
            return await self._switch_locked(
                wanted, cause=f"starting the connector host on target {wanted!r}"
            )

    async def ensure_started(self, target: str | None = None) -> bool:
        """Start the deployment's first child if one has never run.

        This is the serving path's entry point: the first tool call on a
        switch-capable deployment brings the baseline child up, and every call
        after that finds it already there. It starts a child exactly once —

        * **A child that has died is not restarted here.** The call that finds
          it dead is refused, and the restart is :meth:`serving_proxy`'s, which
          names it in the refusal.
        * **The baseline start is not probed.** The probe is the gate that
          protects a *working* session from being swapped onto a target that
          cannot answer; on the first start there is no session to protect and
          no traffic to swap, and refusing to bring the server up over it would
          leave the deployment with no control system at all rather than one
          whose failures are reported per call — which is exactly what the
          in-process connector this replaces did.

        Returns:
            Whether a live child exists now.

        Raises:
            SwitchError: The baseline child could not be spawned or verified.
                Nothing is cached from a failed start, so the next call retries.
        """
        async with self._lock:
            if self._started:
                return self._live_child() is not None
            wanted = self._target if target is None else target
            await self._switch_locked(
                wanted,
                cause=f"starting the connector host on target {wanted!r}",
                probe=False,
            )
            return True

    async def switch(self, target: str) -> dict[str, Any]:
        """Move the session to *target*, spawn-then-swap, under the lock.

        A switch whose destination is already active *and* served is already
        done: nothing is spawned, and the result says so with
        ``target_changed`` false. Every gate above this one is evaluated before
        the lock is taken, so two callers can both be told to go to the same
        place and both be right when they were told — and the one that arrives
        second would otherwise replace a working child with an identical one,
        costing the session every connection it holds to change nothing.

        Args:
            target: The destination.

        Raises:
            SwitchError: The target could not be derived, names no probe
                channel, or the new child failed to spawn, verify or probe. In
                every case the previous child is untouched and still active.
        """
        async with self._lock:
            return await self._switch_locked(
                target,
                cause=(f"the control-system target switch from {self._target!r} to {target!r}"),
            )

    async def serving_proxy(self) -> ConnectorHostProxy:
        """The live child's proxy, resolved under the lock; a dead child refuses this call.

        Every call a tool makes resolves the child here, so a handle bound to
        the control system always reaches the child serving it now. A child
        found dead is restarted once, on the target of record, by starting one
        when none is live — never by force, so a call that finds the child
        another call already restarted is served by it — and the call that
        found it is refused with :class:`NoConnectorHostError`, whose
        ``recovery`` names the restart or its refusal. Nothing is retried.

        Raises:
            NoConnectorHostError: No child was live when this call resolved it.
                A manager that is not started (it never was, or it is shutting
                down) restarts nothing.
        """
        async with self._lock:
            child = self._live_child()
            if child is not None:
                return child.proxy
            if not self._started:
                raise NoConnectorHostError(self._target, self._generation)
            recovery = await self._start_one_if_none_is_live()
            raise NoConnectorHostError(self._target, self._generation, recovery=(recovery,))

    async def _start_one_if_none_is_live(self) -> RecoveryRecord:
        """Start a child on the target of record when none is live; say what happened.

        Called under the lock. The previous child is gone, so there is nothing
        to drain and nothing a ``force`` could replace.
        """
        try:
            await self._switch_locked(
                self._target,
                cause=f"restarting the connector host on target {self._target!r}",
            )
        except SwitchError as error:
            return {
                "action": RecoveryAction.RESPAWN_REFUSED,
                "text": "Starting a fresh connector-host child on the same target failed "
                f"({error.detail}); control-system calls are refused until one is running.",
            }
        return {
            "action": RecoveryAction.CHILD_REPLACED,
            "text": "The connector-host child had exited; a fresh one was started on the "
            "same target. This call was refused and not retried; the next call is served.",
        }

    async def replace_child(self, proxy: ConnectorHostProxy) -> bool:
        """Replace the child *proxy* belongs to, once, on the same target.

        Under the lock, so two calls that saw one failure replace one child: a
        child that is no longer the one serving — another call or a switch
        already replaced it — is left alone. A live child is replaced by force
        (it is wedged, or its connector is lost); when none is live, one is
        started. The generation does not move.

        Returns:
            ``True`` when a fresh child was started, ``False`` when *proxy*'s
            child had already been replaced.

        Raises:
            SwitchError: The fresh child could not be started; the previous
                child, if it is alive, still serves.
        """
        async with self._lock:
            child = self._live_child()
            if child is not None and child.proxy is not proxy:
                return False
            await self._switch_locked(
                self._target,
                cause=f"replacing the connector host on target {self._target!r}",
                force=child is not None,
            )
            return True

    async def respawn_same_target(self) -> dict[str, Any]:
        """Replace the child with a fresh one on the same target.

        The process is replaced, the target is not, and the generation
        therefore does not move — nothing a pinned holder was promised has
        changed. The session-control reconciler calls it to move a child onto
        a gateway chosen under a narrowed posture.
        """
        async with self._lock:
            return await self._switch_locked(
                self._target,
                cause=f"respawning the connector host on target {self._target!r}",
                force=True,
            )

    async def reconcile(
        self, target: str, generation: int, *, launch: bool = False
    ) -> dict[str, Any]:
        """Bring this server into line with the record, under the lock.

        The reconcile loop's one entry point. *target* and *generation* are the
        deployment's, read from the control-context record whose owner minted
        them; this method never decides either, it only makes this server agree
        with them and says what it did.

        Four answers, and the difference between them is what is running and
        whether the caller asked for a child:

        * **No live child, not asked to launch.** Both values are adopted in
          memory and nothing is published. Nothing is bound to a generation, so
          nothing can be bound to the wrong one, and a report claiming
          otherwise would let the fleet count a server that has launched
          nothing as arrived. The first launch then comes up on the adopted
          target and reports the adopted generation, which is how a server
          joining a deployment already on generation 7 reports 7 and mints
          nothing.
        * **No live child, asked to launch.** The first child comes up on
          *target* with *generation* assigned and is published like any swap.
          This is a record that moved UNDER a running server: the operator who
          moved it is waiting for every live server to report the generation,
          and a server that adopted silently would keep that wait open until
          the client's own deadline. The launch is not probed, for the reason
          the deployment's first launch never is — nothing is serving, so
          there is no working session to protect from a target that cannot
          answer, and the failure is reported per call instead. A launch that
          does not come up is reported ``failed`` against *generation*.
        * **A live child on this target.** The generation is adopted and
          republished against the child already serving it: nothing is spawned,
          nothing is retired, and the connections the session holds survive. A
          posture realignment left pending by the reconcile loop stays pending
          and runs after this — a change of generation is not a change of
          posture, and the child that would have to be rebuilt for one is the
          same child that is still serving here.
        * **A live child on a different target.** The ordinary spawn-then-swap,
          with *generation* assigned. The new child reads the posture store on
          the way up, which is why the loop drops its pending realignment on
          this answer and not on the one above.

        Returns:
            ``{target, generation, previous_target, previous_generation,
            target_changed, generation_changed, respawned, child_pid,
            published}`` — the same keys whichever answer ran, so a caller
            reporting the outcome does not have to know which one it got.

        Raises:
            SwitchError: The swap failed. This server keeps *generation* and
                has already reported ``failed`` against it; the previous child,
                if there was one, is still serving its own target.
        """
        async with self._lock:
            previous_target = self._target
            previous_generation = self._generation
            child = self._live_child()
            if child is None and not launch:
                self._target = target
                self._generation = int(generation)
                logger.info(
                    "Adopted target %r (generation %s) from the control-context record with "
                    "no connector host running; the first launch will come up on it",
                    target,
                    generation,
                )
                return self._reconciled(previous_target, previous_generation, published=False)
            if child is None:
                result = await self._switch_locked(
                    target,
                    cause=(
                        f"launching the connector host on the control-context record's "
                        f"target {target!r} (generation {generation})"
                    ),
                    probe=False,
                    generation=generation,
                )
                return self._reconciled(
                    previous_target,
                    previous_generation,
                    published=bool(result["published"]),
                    child_pid=result["child_pid"],
                    respawned=True,
                )
            if target == self._target:
                self._generation = int(generation)
                published = False
                if self._generation != previous_generation:
                    logger.info(
                        "Adopted generation %s on target %r without respawning: pid %s already "
                        "serves it",
                        generation,
                        target,
                        child.pid,
                    )
                    published = self._publish(target, child.pid)
                return self._reconciled(
                    previous_target,
                    previous_generation,
                    published=published,
                    child_pid=child.pid,
                )
            result = await self._switch_locked(
                target,
                cause=(
                    f"reconciling the connector host from {self._target!r} to the "
                    f"control-context record's target {target!r} (generation {generation})"
                ),
                generation=generation,
            )
            return self._reconciled(
                previous_target,
                previous_generation,
                published=bool(result["published"]),
                child_pid=result["child_pid"],
                respawned=True,
            )

    def _reconciled(
        self,
        previous_target: str,
        previous_generation: int,
        *,
        published: bool,
        child_pid: int | None = None,
        respawned: bool = False,
    ) -> dict[str, Any]:
        """The one shape :meth:`reconcile` answers in, whichever branch ran."""
        return {
            "target": self._target,
            "generation": self._generation,
            "previous_target": previous_target,
            "previous_generation": previous_generation,
            "target_changed": self._target != previous_target,
            "generation_changed": self._generation != previous_generation,
            "respawned": respawned,
            "child_pid": child_pid,
            "published": published,
        }

    async def shutdown(self) -> None:
        """Retire the child and clear the state file's record of it.

        The manager stops counting as started: a later invalidation must not
        respawn a child into a server that is on its way out.
        """
        async with self._lock:
            child, self._child = self._child, None
            if child is not None:
                await self._retire(child, "the controls server is shutting down")
            if self._started:
                self._started = False
                try:
                    target_state.record_child_pids([])
                except OSError as exc:
                    # Shutting down is not a moment to raise: the children are
                    # already gone, and the worst a stale record costs is one
                    # skipped kill in the next server's sweep.
                    logger.warning("Could not clear the child PIDs from the state file: %s", exc)

    # -- the switch --------------------------------------------------------

    async def _switch_locked(
        self,
        target: str,
        *,
        cause: str,
        probe: bool = True,
        force: bool = False,
        generation: int | None = None,
    ) -> dict[str, Any]:
        """Spawn-then-swap, and report a launch that leaves nothing serving.

        Args:
            target: The destination.
            cause: What to attribute the previous child's retirement to.
            probe: Whether to prove the candidate with a real read. False only
                when nothing is serving yet — the deployment's first child, or
                a childless server whose record moved — so there is no working
                session to protect.
            force: Replace the child even when it already serves *target*.
            generation: The generation the record's owner minted for this move,
                **assigned** on the way through. ``None`` on a path that is not
                reconciling to the record — a first launch, a respawn, a direct
                switch — which lands on whatever generation this server has
                already adopted rather than inventing the next one.
        """
        try:
            return await self._spawn_then_swap(
                target, cause=cause, probe=probe, force=force, generation=generation
            )
        except SwitchError as error:
            self._report_failed_launch(generation, error)
            raise

    def _report_failed_launch(self, generation: int | None, error: SwitchError) -> None:
        """Publish ``failed`` when the failure left this server serving nothing.

        Two failures are worth the fleet's attention, and they are the two that
        leave this server unable to answer for the target the deployment is on:
        the **first launch**, after which nothing is serving at all, and a
        **swap toward the record**, after which this server is knowingly on the
        target the deployment has moved off. Both keep the generation they were
        reaching for, so the block names the generation readers are waiting on
        rather than the one this server has given up on — the report is what
        refuses this server's MCP writes and its session's launches (FR-8), and
        a failure filed against a stale generation would refuse nothing.

        Every other failure is *not* reported, because the session did not lose
        anything: a deliberate respawn and a direct switch both leave the
        previous child serving its target (spawn-then-swap never tears the old
        one down for a candidate that will not come up), and publishing
        ``failed`` for them would refuse writes on a session whose connector is
        working.

        Never raises: this runs while a :class:`SwitchError` is propagating, and
        an unwritable report must not replace the failure the caller has to see.
        """
        if generation is not None:
            self._generation = int(generation)
        elif self._live_child() is not None:
            return
        try:
            target_state.publish_last_switch(
                {
                    "generation": self._generation,
                    "status": target_state.SWITCH_FAILED,
                    "reason": error.reason,
                    "detail": error.detail,
                }
            )
        except OSError as exc:
            logger.error(
                "The launch on target %r failed at stage %r, and the failure could not be "
                "reported to this server's report file: %s. Other sessions will keep "
                "waiting for a terminus this server can no longer publish",
                error.target,
                error.stage,
                exc,
            )

    async def _spawn_then_swap(
        self,
        target: str,
        *,
        cause: str,
        probe: bool,
        force: bool,
        generation: int | None,
    ) -> dict[str, Any]:
        derived = self._derive(target)
        derivation = derived.derivation
        if not force:
            settled = self._already_served(target, derivation)
            if settled is not None:
                return settled
        # ``probe`` is false only when nothing is serving yet — the deployment's
        # first child, or a childless server whose record moved — where there is
        # no working session to protect. See ensure_started() and reconcile().
        probe_channel = self._probe_channel(target, derivation) if probe else ""

        fallback: dict[str, Any] | None = None
        try:
            candidate, derived = await self._launch(
                target, derived, probe_channel, first_child=not probe
            )
            derivation = derived.derivation
        except SwitchError as exc:
            read_derivation = self._read_role_fallback(derivation, exc)
            dead = derivation.selected_endpoint()
            if read_derivation is None or dead is None:
                raise
            logger.warning(
                "The %r gateway for target %r at %s:%s failed its readiness probe; "
                "retrying through the %r gateway so the session can reach the target. "
                "A write on this session routes to the read-only gateway, which is "
                "expected to refuse it, until the write gateway is served again.",
                ROLE_WRITE_ACCESS,
                target,
                dead.host,
                dead.port,
                ROLE_READ_ONLY,
            )
            derivation = read_derivation
            try:
                # The child is still armed as derived; only the gateway it may
                # select moved, so the posture it is held to is the same one.
                candidate, retried = await self._launch(
                    target,
                    replace(derived, derivation=derivation),
                    probe_channel,
                    without_write_gateway=True,
                    first_child=not probe,
                )
            except SwitchError as retry_error:
                if retry_error.stage != STAGE_PROBE:
                    raise
                # Both probes failed. The surfaced error is the read-role one —
                # the last thing actually probed — but the operator gets the
                # whole story: the write gateway failed first, so this is not
                # one flaky endpoint but a target with no reachable gateway.
                raise SwitchError(
                    retry_error.target,
                    retry_error.stage,
                    retry_error.reason,
                    f"{retry_error.detail} The {ROLE_WRITE_ACCESS!r} gateway at "
                    f"{dead.host}:{dead.port} was probed first and also failed, so no "
                    f"configured gateway for target {target!r} is answering.",
                    verification=retry_error.verification,
                    gateway=retry_error.gateway,
                ) from None
            derivation = retried.derivation
            fallback = {
                "host": dead.host,
                "port": dead.port,
                "detail": (
                    f"The {ROLE_WRITE_ACCESS!r} gateway at {dead.host}:{dead.port} failed "
                    f"its readiness probe, so the session reached target {target!r} through "
                    f"the {ROLE_READ_ONLY!r} gateway instead. Reads are unaffected; a write "
                    "routes to the read-only gateway and is expected to be refused there "
                    "until the write gateway is served again."
                ),
            }

        # The active child stays active right through the retirement: a tool
        # that calls in while A is draining is refused *by A*, with the switch
        # as the reason, which is a different and truer answer than the
        # no-child state it would see if the reference were cleared first.
        previous = self._child
        drained = True
        if previous is not None:
            drained = await self._retire(previous, cause)

        # Assigned, never incremented: the record's owner is the only process
        # that mints a generation, and a server that counted its own switches
        # would give one deployment two different generation n+1s.
        if generation is not None:
            self._generation = int(generation)
        previous_target = self._target
        self._target = target
        self._child = candidate
        self._started = True

        published = self._publish(target, candidate.pid)

        endpoint = derivation.selected_endpoint()
        logger.info(
            "Connector host now on target %r (generation %s, pid %s, type %r)",
            target,
            self._generation,
            candidate.pid,
            derivation.connector_type,
        )
        result: dict[str, Any] = {
            "target": target,
            "generation": self._generation,
            "previous_target": previous_target,
            "target_changed": target != previous_target,
            "connector_type": derivation.connector_type,
            "selected_role": derivation.selected_role,
            "endpoint": endpoint.as_dict() if endpoint is not None else None,
            "probe_channel": probe_channel,
            "child_pid": candidate.pid,
            "previous_drained": drained,
            "drain_timeout_s": self._drain_timeout(),
            "published": published,
        }
        if fallback is not None:
            result["write_gateway_fallback"] = fallback
        return result

    def _already_served(self, target: str, derivation: TargetDerivation) -> dict[str, Any] | None:
        """The answer for a switch whose destination is already being served.

        Both halves of the condition matter. The **target of record** alone is
        not enough: a child that died outside a switch leaves the session
        pointed at its target with nothing serving it, and answering "already
        there" would strand it with no connector host and call that success. A
        **live child** on that target, though, is the whole of what the caller
        asked for, so the switch is reported as done rather than performed
        again — the destination is not re-derived into a second process, the
        generation does not move, and the connections the session holds survive.

        The fields describe the child that is already running rather than one
        that was just launched: its connector type, the role it reported having
        connected on, and the channel it proved itself with — empty for a child
        that proved itself with none: one launched while nothing was serving
        (the deployment's first, or a childless server whose record moved), and
        a return to a baseline whose block sets no ``probe_channel``. Claiming a
        probe that never ran would be worse than saying so.

        Returns:
            The normal switch result for the running child, or ``None`` when
            this is not that case and the caller should go on and spawn.
        """
        if target != self._target:
            return None
        child = self._live_child()
        if child is None:
            return None
        logger.info(
            "The connector host is already on target %r (generation %s, pid %s); "
            "nothing was spawned and nothing was retired",
            target,
            self._generation,
            child.pid,
        )
        selected_role = child.reported_role() or derivation.selected_role
        endpoint = derivation.endpoints.get(selected_role)
        return {
            "target": target,
            "generation": self._generation,
            "previous_target": self._target,
            "target_changed": False,
            "connector_type": child.connector_type,
            "selected_role": selected_role,
            "endpoint": endpoint.as_dict() if endpoint is not None else None,
            "probe_channel": child.probe_channel,
            "child_pid": child.pid,
            "previous_drained": True,
            "drain_timeout_s": self._drain_timeout(),
            # Nothing happened, so nothing was published: the binding on file
            # is the one the running child landed with and still true.
            "published": False,
        }

    def _publish(self, target: str, child_pid: int) -> bool:
        """Record the completed switch in the state file. Never raises.

        The swap has already happened by the time this runs: child A is dead,
        the generation has moved, and the session *is* on the new target. A
        state file that cannot be written — an unwritable data root, a full
        disk — must therefore not turn a switch that succeeded into an
        exception that says it failed, because the caller would then report the
        old target while every tool call went to the new one. The in-memory
        truth is authoritative and is what the accessors report; the file is
        the copy readers outside this process get, and its failure to update is
        logged loudly and left stale rather than pretended away. The same is
        true of the display metadata republished after it, which is why
        :meth:`publish_display` is fail-soft as well.

        Returns:
            ``True`` when the switch record was updated. The display
            republication is reported only in the log: a switch is not less
            complete for having left one stale identity line behind.
        """
        published = False
        try:
            published = target_state.publish_switch(
                self._target, self._generation, children=[child_pid]
            )
            # The terminus, in the same breath as the binding. A reader deciding
            # whether the fleet has converged is blocked by an ``applying``
            # block until somebody says how it ended, and the child answering
            # its init frame is how it ended — leaving the block to expire would
            # hold every other session for the length of the bound over a swap
            # that finished.
            target_state.publish_last_switch(
                {"generation": self._generation, "status": target_state.SWITCH_APPLIED}
            )
            if not published:
                logger.warning(
                    "No target-state record to publish the switch to %r into; "
                    "the server did not reset its state file at start",
                    target,
                )
        except OSError as exc:
            logger.error(
                "The switch to %r (generation %s) succeeded, but its state file could not be "
                "written: %s. Readers outside this server will keep seeing the previous "
                "target until the next successful write",
                target,
                self._generation,
                exc,
            )
        # The identity readers render moved with the switch: a different target
        # is active, served through a role the deployment's posture chose. It is
        # republished here rather than left at what start-up rendered.
        self.publish_display()
        return published

    def _derive(self, target: str) -> _Derived:
        """The destination's derivation, or a refusal naming what is missing.

        The write posture handed in is the write verdict for *target*
        (:func:`_writes_allowed`), not the config's tier: the child selects its
        gateway on its own write guard's verdict — the login's switch for the
        machine among its terms — so a parent deriving from the tier alone
        would expect ``write_access`` from a child whose switch is off — and
        ``verify_host_report``, comparing the two, would abort the switch over
        a disagreement neither side got wrong.

        The verdict is taken once and returned with the derivation, so the
        derivation and the post-connect check of the child's reported posture
        judge one snapshot of it.
        """
        readonly_run = is_readonly_run()
        writes = False if readonly_run else _writes_allowed(self._config.control_system, target)
        try:
            derivation = derive_endpoints(
                self._config.raw,
                target,
                writes_enabled=writes,
                readonly_run=readonly_run,
                config_path=self._config_file(),
            )
        except ValueError as exc:
            raise SwitchError(target, STAGE_TARGET, REASON_TARGET_UNRESOLVABLE, str(exc)) from exc
        return _Derived(derivation=derivation, readonly_run=readonly_run, writes_enabled=writes)

    def _read_role_fallback(
        self, derivation: TargetDerivation, error: SwitchError
    ) -> TargetDerivation | None:
        """The read-role derivation a failed write-role probe falls back to.

        Reaching a target at all is a stronger requirement than reaching it
        write-capable: a ``write_access`` row that is configured but served by
        nothing must not make the target unreachable — least of all the
        deployment baseline, whose return leg exists so a session can always
        come home (issue #718). The fallback therefore applies to every probed
        switch, not only the return leg, and it mirrors the ``connect()``
        fallback that already lands a write-armed deployment *without* a write
        gateway on ``read_only`` with a warning.

        Only a **probe**-stage failure qualifies: the probe is the reachability
        check, so its failure is evidence about the gateway. A spawn or
        verification failure says the child or the config is wrong, and
        retrying those through another gateway would paper over a different
        disease.

        Returns:
            The same derivation with ``read_only`` selected, or ``None`` when
            the failure is not one a read-role retry could answer.
        """
        if error.stage != STAGE_PROBE:
            return None
        if derivation.selected_role != ROLE_WRITE_ACCESS:
            return None
        if ROLE_READ_ONLY not in derivation.endpoints:
            return None
        return replace(derivation, selected_role=ROLE_READ_ONLY)

    def _probe_channel(self, target: str, derivation: TargetDerivation) -> str:
        """The channel the destination proves itself with, or a refusal.

        Eligibility already reports a missing ``probe_channel``; re-checking it
        here costs one dictionary lookup and keeps the manager's own contract
        closed — a target with nothing to probe must never reach a spawn.

        The deployment baseline is the exception, and it is the one eligibility
        makes too: coming home is what a session does when nothing else can be
        proven, so a baseline block that names no probe channel is returned to
        unprobed rather than turned into a target a session can leave and never
        come back to. Every other stage of the switch still applies.
        """
        block = _connector_block(self._config.raw, derivation.connector_type)
        channel = block.get(PROBE_CHANNEL_KEY)
        if not isinstance(channel, str) or not channel.strip():
            if target == self._baseline:
                logger.warning(
                    "Returning to the deployment baseline %r without a readiness probe: "
                    "'control_system.connector.%s.%s' is not set, so nothing reads a "
                    "channel through the new connection before it goes active. Set that "
                    "key to a channel this target serves.",
                    target,
                    derivation.connector_type,
                    PROBE_CHANNEL_KEY,
                )
                return ""
            raise SwitchError(
                target,
                STAGE_PROBE_CHANNEL,
                REASON_PROBE_CHANNEL_MISSING,
                f"'control_system.connector.{derivation.connector_type}.{PROBE_CHANNEL_KEY}' "
                f"is not set. The switch reads that channel to prove target {target!r} is "
                "reachable before making it active, so a target without one is never "
                "switched to.",
            )
        return channel.strip()

    async def _launch(
        self,
        target: str,
        derived: _Derived,
        probe_channel: str,
        *,
        without_write_gateway: bool = False,
        first_child: bool = False,
    ) -> tuple[_Child, _Derived]:
        """Spawn, verify and probe a child, re-deriving once if the verdict moved.

        The verdict is taken in :meth:`_derive` and again by the child as it
        connects, so a switch turned on or off in between leaves the child
        reporting the other posture. That is a verdict that moved, not a
        disagreement: when the verdict taken again now equals what the child
        reported, the candidate is discarded, the destination re-derived and
        launched once more, as the connector pool does. A mismatch the verdict
        does not explain — or a second one — is refused by verification.

        Returns:
            The child, and the derivation it was launched and verified under.
        """
        try:
            child = await self._launch_once(
                target,
                derived,
                probe_channel,
                without_write_gateway=without_write_gateway,
                first_child=first_child,
                may_rederive=True,
            )
            return child, derived
        except _WritesMoved:
            logger.info(
                "The write verdict for target %r moved while its child connected; "
                "re-deriving and launching once more",
                target,
            )
        rederived = self._derive(target)
        if without_write_gateway and ROLE_READ_ONLY in rederived.derivation.endpoints:
            rederived = replace(
                rederived,
                derivation=replace(rederived.derivation, selected_role=ROLE_READ_ONLY),
            )
        child = await self._launch_once(
            target,
            rederived,
            probe_channel,
            without_write_gateway=without_write_gateway,
            first_child=first_child,
            may_rederive=False,
        )
        return child, rederived

    def _writes_moved(self, target: str, derived: _Derived, report: dict[str, Any]) -> bool:
        """Whether a writes mismatch in *report* is a verdict that moved.

        True only when the child reports the other posture *and* the verdict,
        taken again now, has moved to it. A readonly run is never one: its
        report carries the tier, not the verdict.
        """
        if derived.readonly_run or report.get("writes_enabled") is not (not derived.writes_enabled):
            return False
        return _writes_allowed(self._config.control_system, target) is not derived.writes_enabled

    async def _launch_once(
        self,
        target: str,
        derived: _Derived,
        probe_channel: str,
        *,
        without_write_gateway: bool,
        first_child: bool,
        may_rederive: bool,
    ) -> _Child:
        """Spawn, verify and probe a child — or leave nothing behind.

        With ``without_write_gateway`` the child's init payload omits the
        connector's ``write_access`` gateway row, so the child runs
        ``connect()``'s documented absent-row fallback — ``read_only`` with a
        warning — and never even learns where the write gateway is. The caller
        passes a derivation whose selected role is ``read_only`` to match.

        ``first_child`` is true only for the deployment's very first child,
        which has no session to protect.
        """
        derivation = derived.derivation
        process = await self._spawn(target)
        # One reader object, held by both the proxy and this record: retiring it
        # is how the parent names the reason the proxy's stream ended.
        reader = AttributedReader(process.stdout)
        # A call that names no timeout of its own still ends: a child silent
        # past this deadline raises ChildUnresponsiveError, which the error
        # handler answers by pinging the child and replacing it if it is wedged.
        proxy = ConnectorHostProxy(reader, process.stdin, deadline_s=DEFAULT_CALL_DEADLINE_S)
        try:
            report = await _launch_request(
                target,
                process,
                proxy,
                "init",
                self._init_kwargs(
                    target,
                    derivation.connector_type,
                    without_write_gateway=without_write_gateway,
                ),
                self._spawn_timeout_s,
                STAGE_SPAWN,
                self._terminate_grace_s,
            )
            if not isinstance(report, dict):
                raise SwitchError(
                    target,
                    STAGE_SPAWN,
                    REASON_SPAWN_FAILED,
                    f"The connector-host child for target {target!r} answered its init frame "
                    f"with {type(report).__name__}, not the post-connect report.",
                )
            if may_rederive and self._writes_moved(target, derived, report):
                raise _WritesMoved
            verification = verify_host_report(
                derivation,
                report,
                readonly_run=derived.readonly_run,
                writes_enabled=derived.writes_enabled,
            )
            if not verification.ok:
                raise SwitchError(
                    target,
                    STAGE_VERIFY,
                    REASON_VERIFICATION_FAILED,
                    f"Refusing target {target!r}: {verification.detail}",
                    verification=verification,
                )
            if probe_channel:
                probe_timeout = self._probe_timeout()
                try:
                    await _launch_request(
                        target,
                        process,
                        proxy,
                        "spawn_probe",
                        {"channel": probe_channel, "timeout": probe_timeout},
                        probe_timeout,
                        STAGE_PROBE,
                        self._terminate_grace_s,
                    )
                except SwitchError as exc:
                    # The probe channel alone does not say which endpoint would
                    # not answer; the derivation this child was launched from
                    # does. Raised richer, not merely logged, because the
                    # refusal is the only thing the operator sees.
                    raise _name_probed_gateway(exc, derivation) from None
            else:
                # Two silences, and the operator has to be able to tell them
                # apart: the deployment's very first child, which had no session
                # to protect, and any later child, which is swapping a working
                # session out. Which one this is the caller knows, not the
                # liveness of the child being replaced.
                if not first_child:
                    logger.info(
                        "Connector host for target %r started without a readiness probe: "
                        "the deployment baseline's block names no probe channel, so the "
                        "child now taking the session over read nothing through its new "
                        "connection first",
                        target,
                    )
                else:
                    logger.info(
                        "Connector host for target %r started without a readiness probe: "
                        "this is the deployment's first child, so there is no session to "
                        "protect",
                        target,
                    )
        except BaseException:
            # Nothing survives a failed launch: the previous child is still the
            # active one, and a spare process on the destination's gateway is
            # exactly the thing this design exists to prevent.
            await kill_host(
                process,
                proxy,
                reader,
                reason=f"The connector-host child for target {target!r} failed to start.",
                grace_s=self._terminate_grace_s,
            )
            raise

        return _Child(
            target=target,
            connector_type=derivation.connector_type,
            probe_channel=probe_channel,
            process=process,
            proxy=proxy,
            reader=reader,
            report=report,
        )

    async def _spawn(self, target: str) -> Any:
        env = host_env()
        try:
            return await spawn_host(self._python, env)
        except OSError as exc:
            raise SwitchError(
                target,
                STAGE_SPAWN,
                REASON_SPAWN_FAILED,
                f"Could not spawn a connector-host child for target {target!r}: {exc}",
            ) from exc

    def _config_file(self) -> str | None:
        """The project config file every child is handed, resolved, or ``None``.

        The one answer to "which file does the child read": the derivation, the
        display and the init payload all take it from here, so an unset
        virtual-accelerator gateway port is filled from the same file on both
        sides of the pipe.
        """
        config_path = getattr(self._config, "config_path", None)
        return str(Path(config_path).resolve()) if config_path else None

    def _init_kwargs(
        self, target: str, connector_type: str, *, without_write_gateway: bool = False
    ) -> dict[str, Any]:
        """The init payload: the section as resolved here, plus this run's posture."""
        control_system = self._config.control_system
        if without_write_gateway:
            control_system = _without_write_gateway(control_system, connector_type)
        kwargs: dict[str, Any] = {
            "control_system": control_system,
            "target": target,
        }
        config_file = self._config_file()
        if config_file:
            kwargs["config_file"] = config_file
        if is_readonly_run():
            # Restriction only. The child cannot be granted writes by launch
            # payload; its own write verdict is the only thing that ever
            # allows them.
            kwargs["execution_mode"] = "readonly"
        # The type to build, when the application registry added it here: the
        # child loads no registry. An osprey-connectors without the export
        # hands on nothing, and such a name stays unknown in the child.
        from osprey_connectors.factory import ConnectorFactory

        export = getattr(ConnectorFactory, "registered_control_system_paths", None)
        registered = export([connector_type]) if export is not None else {}
        if registered:
            kwargs["connectors"] = registered
        return kwargs

    # -- retirement --------------------------------------------------------

    async def _retire(self, child: _Child, cause: str) -> bool:
        """Stop new work, drain, and kill. Never raises.

        Returns:
            ``True`` when the child was drained before the deadline, ``False``
            when it was killed with requests still in flight — those requests
            complete with a :class:`ConnectionError` naming *cause*.
        """
        timeout = self._drain_timeout()
        try:
            child.proxy.refuse_new_requests(cause)
            drained = await child.proxy.drain(timeout)
            if drained:
                await stop_host(child.process, child.proxy, grace_s=self._terminate_grace_s)
                return True

            logger.warning(
                "Drain deadline of %ss expired on the connector-host child %s for target %r; "
                "killing it with requests still in flight (%s)",
                timeout,
                child.pid,
                child.target,
                cause,
            )
            await kill_host(
                child.process,
                child.proxy,
                child.reader,
                reason=(
                    f"{cause} killed the connector-host child serving target {child.target!r} "
                    f"after its {timeout}s drain deadline expired with this request in flight"
                ),
                grace_s=self._terminate_grace_s,
            )
            return False
        except Exception:  # pragma: no cover - defensive
            logger.warning("Error retiring connector-host child %s", child.pid, exc_info=True)
            # The child still has to go, and whatever was in flight on it still
            # has to be told why — an unexpected failure in the orderly path is
            # not a reason to leave a caller waiting on a pipe nobody will
            # answer, nor to leave it guessing at the cause.
            with contextlib.suppress(Exception):
                await kill_host(
                    child.process,
                    child.proxy,
                    child.reader,
                    reason=cause,
                    grace_s=self._terminate_grace_s,
                )
            return False

    # -- config ------------------------------------------------------------

    def _target_switch_value(self, key: str) -> Any:
        """The ``control_system.target_switch`` leaf *key*, or ``None`` when unset."""
        section = self._config.control_system
        switch = section.get("target_switch") if isinstance(section, dict) else None
        return switch.get(key) if isinstance(switch, dict) else None

    def _drain_timeout(self) -> float:
        """The drain bound: the override, then the config key, then the default.

        Zero is a bound, and the outgoing child is torn down without waiting. A
        value that is not a number of seconds of zero or more is logged and
        replaced by the default.
        """
        if self._drain_override is not None:
            return max(float(self._drain_override), 0.0)
        value = self._target_switch_value(DRAIN_TIMEOUT_KEY)
        if value is None:
            return DEFAULT_DRAIN_TIMEOUT_S
        seconds = non_negative_seconds(value)
        if seconds is not None:
            return seconds
        logger.warning(
            "control_system.target_switch.%s is %r, which is not a number of seconds of zero"
            " or more; using %ss",
            DRAIN_TIMEOUT_KEY,
            value,
            DEFAULT_DRAIN_TIMEOUT_S,
        )
        return DEFAULT_DRAIN_TIMEOUT_S

    def _probe_timeout(self) -> float:
        """The readiness-probe bound: the override, then the config key, then the default.

        Unlike the drain, zero is refused: the child refuses a probe bound that
        is not positive, so zero would make every probed switch fail. It is
        logged and replaced by the default.
        """
        if self._probe_override is not None:
            return float(self._probe_override)
        value = self._target_switch_value(PROBE_TIMEOUT_KEY)
        if value is None:
            return DEFAULT_PROBE_TIMEOUT_S
        seconds = positive_seconds(value)
        if seconds is not None:
            return seconds
        logger.warning(
            "control_system.target_switch.%s is %r, which is not a positive number of seconds;"
            " using %ss",
            PROBE_TIMEOUT_KEY,
            value,
            DEFAULT_PROBE_TIMEOUT_S,
        )
        return DEFAULT_PROBE_TIMEOUT_S


def _name_probed_gateway(error: SwitchError, derivation: TargetDerivation) -> SwitchError:
    """The same probe failure, naming the gateway the probe ran through.

    A target that derives no endpoint (the simulator in process, a gatewayless
    deployment) has
    nothing to add, and the error passes through unchanged.
    """
    endpoint = derivation.selected_endpoint()
    if endpoint is None:
        return error
    role = derivation.selected_role
    return SwitchError(
        error.target,
        error.stage,
        error.reason,
        f"{error.detail} The probe ran through the {role!r} gateway at "
        f"{endpoint.host}:{endpoint.port}.",
        verification=error.verification,
        gateway={"role": role, "host": endpoint.host, "port": endpoint.port},
    )


def _without_write_gateway(section: dict[str, Any], connector_type: str) -> dict[str, Any]:
    """A deep copy of the ``control_system`` section, minus one write gateway.

    A child launched with this payload sees a deployment whose write gateway
    was never configured, which is the case ``connect()`` already handles by
    routing through ``read_only`` with a warning. Stripping the row — rather
    than teaching the child a role override — keeps the fallback on that
    single documented path, and means the fallback child cannot route anything
    to the write gateway even by accident: it never learns the endpoint.
    """
    stripped = copy.deepcopy(section)
    connector = stripped.get("connector")
    block = connector.get(connector_type) if isinstance(connector, dict) else None
    gateways = block.get("gateways") if isinstance(block, dict) else None
    if isinstance(gateways, dict):
        gateways.pop(ROLE_WRITE_ACCESS, None)
    return stripped
