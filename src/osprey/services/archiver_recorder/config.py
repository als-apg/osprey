"""What the recorder reads out of a deployment's rendered ``config.yml``.

Two blocks, both written by the profile's ``va_archiver:`` block (see
``osprey/cli/build_profile_archiver.py``) and neither duplicated here:

* ``archiver.mongodb_archiver.*`` — where the store is and how to authenticate,
  the same keys ``MongoDBArchiverConnector`` reads, so the writer and the reader
  cannot end up pointed at different collections.
* ``va_archiver.*`` — the cadences and retention spans that decide the shape of
  what gets written.

Nothing in this package carries a default for either. A missing key is an
error naming the key, not a silent fallback: a recorder that invented its own
cadence would write an archive whose density disagreed with the seeded half of
the very same collection, and nothing downstream would notice.

One value here does not come from the file: the store's address. The rendered
connection block is written for the HOST side — the agent runs there and reaches
the store on loopback at its published port — which inside the compose network
names this container's own loopback. The compose template hands the container
the store's network alias and container port instead, and those win.

That override is NOT defined here. It is read through
``MongoDBArchiverConnector``'s :func:`~osprey_connectors.archiver.address_overrides`,
where the contract is stated, so this service and the agent's connector cannot
drift apart on the variable names, on what an empty value means, or on how the
port is typed. Two readers of one convention have to agree on its edges.

Settings are resolved once. The one thing re-read on every poll is
:class:`RecordingFacts` — whether the endpoint the ``va`` target dials is still
this deployment's own virtual accelerator — and it is read out of the same file
through the same resolvers the roster and the target switch use, for the same
reason: a guard that works out privately what the reader it guards resolves can
disagree with it, and the disagreement is the bypass.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import yaml

from osprey.mcp_server.control_system.target_eligibility import endpoint_is_virtual_accelerator
from osprey_connectors.archiver import address_overrides

# The recorded endpoint is derived, never re-read: `derive_endpoints` is the same
# resolver the roster's label and the target switch use, so this service and the
# surfaces an operator reads cannot come to different answers about where the
# `va` target lands. Imported at module scope because it costs nothing this
# service does not already pay — it pulls in `osprey_connectors` and the standard
# library and nothing else, no Channel Access stack, no PVA, no Mongo driver.
from osprey_connectors.connection import read_connection_settings
from osprey_connectors.ipc import derive_endpoints
from osprey_connectors.simulation.values import is_waveform
from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    VARIABLES_FILE,
    NoSimulatorView,
    SimulatorView,
)
from osprey_connectors.simulator import virtual_accelerator_port
from osprey_connectors.types import TARGET_VA

#: Where the compose template mounts the render's simulator view,
#: ``build/data/simulator``: the same directory the virtual accelerator serves
#: from, so the recorder and the IOC read one ``addresses.json``.
DEFAULT_DATA_DIR = "/data/simulator"

#: Rendered-config subtree holding the connection keys (mirrors
#: ``build_profile_archiver.CONNECTION_CONFIG_PREFIX``).
_CONNECTION_PREFIX = ("archiver", "mongodb_archiver")

#: The login under the connection block.
_AUTH_PREFIX = (*_CONNECTION_PREFIX, "auth")

#: Rendered-config subtree holding the archive-shape knobs (mirrors
#: ``build_profile_archiver.KNOBS_CONFIG_PREFIX``).
_KNOBS_PREFIX = ("va_archiver",)

logger = logging.getLogger(__name__)


class RecorderConfigError(RuntimeError):
    """The deployment's config cannot back a recorder.

    Raised only from startup paths. Once the recorder is running, a config that
    goes unreadable is a torn read to be waited out, not a reason to stop
    recording — see :func:`read_recording_facts`.
    """


@dataclass(frozen=True)
class RecorderSettings:
    """Everything the recorder needs, resolved once at startup.

    Deliberately not re-read on the poll interval: a cadence or retention
    change alters the shape of the archive, so it goes through the seeder's
    fingerprint check and a redeploy, which restarts this service anyway. What
    IS re-read is :class:`RecordingFacts`, which changes only *whether* the
    machine on the other end is still the one being recorded, not what the
    record looks like.
    """

    host: str
    port: int
    database: str
    collection: str
    auth_source: str
    username: str
    password_env: str
    timeout_s: int
    cadence_sec: int
    tail_cadence_sec: int
    poll_sec: int
    hot_span_hours: int
    retention_days: int
    #: A CA file to trust for the store (``tls.ca_bundle``); ``None`` keeps TLS off.
    ca_bundle: str | None = None
    #: Seconds between recorded traces of a waveform stored as block means
    #: (``waveform_reduced_cadence_sec``); ``None`` is the tail cadence, as the
    #: seed reads it.
    waveform_reduced_cadence_sec: int | None = None

    @property
    def waveform_grid_s(self) -> int:
        """Seconds between recorded traces of a waveform stored as block means.

        The reduced cadence, or the tail cadence where it is not stated. A
        waveform stored whole is recorded at the tail cadence either way
        (:meth:`trace_grid_s`).
        """
        if self.waveform_reduced_cadence_sec is None:
            return self.tail_cadence_sec
        return self.waveform_reduced_cadence_sec

    def trace_grid_s(self, on_reduced_grid: bool = False) -> int:
        """Seconds between recorded traces of one waveform.

        Args:
            on_reduced_grid: Whether the seed's rule puts the waveform on the
                grid of the reduced ones (:attr:`ChannelSet.on_reduced_grid`):
                :attr:`waveform_grid_s` then, the tail cadence otherwise.
        """
        return self.waveform_grid_s if on_reduced_grid else self.tail_cadence_sec


def load_settings(config_path: Path) -> RecorderSettings:
    """Resolve :class:`RecorderSettings` from a rendered ``config.yml``.

    Raises:
        RecorderConfigError: if the file is unreadable, is not a mapping, or is
            missing a key the recorder has no honest default for. The message
            names the key and the block it belongs to, because the fix is
            always a profile edit and a rebuild. Also raised when the block
            names its store by ``url``: that store is one this deployment reads,
            never one it writes.
    """
    config = _load_mapping(config_path)
    connection = _subtree(config, _CONNECTION_PREFIX, config_path)
    knobs = _subtree(config, _KNOBS_PREFIX, config_path)
    if connection.get("url"):
        raise RecorderConfigError(
            f"{config_path}: `{'.'.join((*_CONNECTION_PREFIX, 'url'))}` is set. The recorder "
            "writes only to the store this deployment runs, addressed by host and port."
        )
    auth, ca_bundle = _login_block(connection, config_path)

    # The in-network address override, read through the connector's own helper
    # so this service and the agent's connector cannot come to differ on what an
    # empty value means or on how the port is typed — one convention, one reader.
    override_host, override_port = address_overrides()

    host = override_host or _require(connection, "host", _CONNECTION_PREFIX, config_path)
    port = (
        override_port
        if override_port is not None
        else _as_int(
            _require(connection, "port", _CONNECTION_PREFIX, config_path),
            "port",
            _CONNECTION_PREFIX,
            config_path,
        )
    )

    return RecorderSettings(
        host=str(host),
        port=port,
        database=str(_require(connection, "name", _CONNECTION_PREFIX, config_path)),
        collection=str(_require(connection, "collection", _CONNECTION_PREFIX, config_path)),
        auth_source=str(_require(auth, "source", _AUTH_PREFIX, config_path)),
        username=str(_require(auth, "username", _AUTH_PREFIX, config_path)),
        password_env=str(_require(auth, "password_env", _AUTH_PREFIX, config_path)),
        timeout_s=_int_key(connection, "timeout_s", _CONNECTION_PREFIX, config_path),
        ca_bundle=ca_bundle,
        cadence_sec=_int_key(knobs, "recorder_cadence_sec", _KNOBS_PREFIX, config_path),
        tail_cadence_sec=_int_key(knobs, "recorder_tail_cadence_sec", _KNOBS_PREFIX, config_path),
        poll_sec=_int_key(knobs, "recorder_poll_sec", _KNOBS_PREFIX, config_path),
        hot_span_hours=_int_key(knobs, "hot_span_hours", _KNOBS_PREFIX, config_path),
        retention_days=_int_key(knobs, "retention_days", _KNOBS_PREFIX, config_path),
        waveform_reduced_cadence_sec=_waveform_reduced_cadence(knobs, config_path),
    )


def _waveform_reduced_cadence(knobs: dict[str, Any], config_path: Path) -> int | None:
    """``waveform_reduced_cadence_sec`` where the config states it, held to the tail grid.

    Raises:
        RecorderConfigError: It is not a whole multiple of the tail cadence, so a
            trace would be recorded at an instant the seed stores none at. Also
            when the config states ``waveform_cadence_sec``, the key that set
            one cadence for every waveform: the seed refuses it too.
    """
    if knobs.get("waveform_cadence_sec") is not None:
        raise RecorderConfigError(
            f"cannot record: {config_path}: {_KNOBS_PREFIX}.waveform_cadence_sec is now "
            "waveform_reduced_cadence_sec, the cadence of a waveform stored as block means. "
            "Rename the key in the build profile's `va_archiver` block and rebuild the "
            "project with `osprey build`."
        )
    if knobs.get("waveform_reduced_cadence_sec") is None:
        return None
    cadence = _int_key(knobs, "waveform_reduced_cadence_sec", _KNOBS_PREFIX, config_path)
    tail = _int_key(knobs, "recorder_tail_cadence_sec", _KNOBS_PREFIX, config_path)
    if cadence < 1 or cadence % tail:
        raise RecorderConfigError(
            f"{config_path}: {_KNOBS_PREFIX}.waveform_reduced_cadence_sec ({cadence}) must be a "
            f"whole multiple of recorder_tail_cadence_sec ({tail})"
        )
    return cadence


@dataclass(frozen=True)
class RecordingFacts:
    """What the mounted config says about the machine on the other end.

    Both derived from a single parse of a single file. Two reads could straddle
    a config write and answer from two different configs, and the machine
    described by neither of them would be the one being recorded.
    """

    #: ``control_system.type`` exactly as written, stripped, ``''`` when unset.
    #: Reported, never gated on: it names the machine a session starts on,
    #: and the store is the simulator's whatever that is.
    control_system_type: str
    #: Whether the endpoint the ``va`` target dials is this deployment's own
    #: virtual accelerator — the deployment built one, and the target's
    #: gateways still select it on loopback. See
    #: :func:`_recorded_target_is_virtual_accelerator`.
    virtual_accelerator: bool


def read_recording_facts(config_path: Path) -> RecordingFacts:
    """Read the enablement facts out of the mounted config, right now.

    This is the enablement question, asked again on every poll rather than
    answered once at startup, because repointing the ``va`` target's gateways
    and removing the simulator are documented post-build steps and neither must
    need a redeploy to take effect.

    Raises:
        RecorderConfigError: if the file cannot be read or parsed *at this
            moment*, or has no ``control_system:`` block. Callers keep their
            last known answer instead of acting on it: config writes are
            truncate-in-place, not atomic, so a poll that lands mid-write sees a
            torn file — and treating that as "the machine changed" would stop
            and restart recording on a file write that changed nothing.
    """
    config = _load_mapping(config_path)
    return RecordingFacts(
        control_system_type=_control_system_type(config, config_path),
        virtual_accelerator=_recorded_target_is_virtual_accelerator(config, config_path),
    )


def read_control_system_type(config_path: Path) -> str:
    """Read ``control_system.type`` from the mounted config, right now.

    The narrow question, for a caller that wants only the type. Enablement is
    decided from :func:`read_recording_facts`, which answers this one alongside
    the recorded machine's identity out of the same parse.

    Raises:
        RecorderConfigError: on the same terms as :func:`read_recording_facts`.
    """
    return _control_system_type(_load_mapping(config_path), config_path)


class ChannelSet(Sequence[str]):
    """The addresses to record, in view order, partitioned by value type.

    As a sequence it is every recorded address, exactly the view's ``channels``
    list, so it compares equal to that list. The partition is what decides
    where a reading goes: a scalar channel is one number per instant and goes
    into the per-timestamp snapshot documents, a waveform channel is a trace
    and goes into the waveform collection beside them, one document per
    channel per instant. Neither is ever written into the other's documents.

    The archive's size rule (``va_archiver.waveform_max_elements``,
    ``waveform_oversize`` and ``waveform_reduced_elements``) decides how a
    waveform is stored. ``stored`` holds
    its answer per waveform channel, and a waveform channel it leaves out is
    in ``left_out`` and in neither partition: it is not recorded.
    ``on_reduced_grid`` holds the waveform channels the rule records at the
    cadence of the reduced waveforms; where it is not given, they are the
    ones ``stored`` reduces.
    """

    def __init__(
        self,
        addresses: Sequence[str],
        waveforms: Sequence[str] = (),
        *,
        stored: Mapping[str, Any] | None = None,
        left_out: Sequence[str] = (),
        on_reduced_grid: Sequence[str] | None = None,
    ) -> None:
        self._addresses = tuple(addresses)
        traced = set(waveforms)
        unknown = traced.difference(self._addresses)
        if unknown:
            raise ValueError(f"waveform channels not in the channel set: {sorted(unknown)}")
        omitted = set(left_out)
        if not omitted <= traced:
            raise ValueError(f"left out, but not waveform channels: {sorted(omitted - traced)}")
        self._waveforms = tuple(a for a in self._addresses if a in traced - omitted)
        self._left_out = tuple(a for a in self._addresses if a in omitted)
        self._scalars = tuple(a for a in self._addresses if a not in traced)
        self._stored = {a: plan for a, plan in (stored or {}).items() if a in self._waveforms}
        if on_reduced_grid is None:
            on_reduced_grid = [a for a, plan in self._stored.items() if plan.reduced]
        slowed = set(on_reduced_grid)
        self._on_reduced_grid = tuple(a for a in self._waveforms if a in slowed)

    @property
    def scalars(self) -> tuple[str, ...]:
        """The channels recorded as one number per instant, in view order."""
        return self._scalars

    @property
    def waveforms(self) -> tuple[str, ...]:
        """The channels recorded as traces, in view order."""
        return self._waveforms

    @property
    def left_out(self) -> tuple[str, ...]:
        """The waveform channels the archive's size rule leaves out, in view order."""
        return self._left_out

    @property
    def stored(self) -> Mapping[str, Any]:
        """How each recorded waveform is stored, where the size rule was applied.

        The values are what ``SeedKnobs.stored_waveform`` of
        ``osprey_connectors.simulation.archive`` returns; the store hands them
        to ``waveform_document``.
        """
        return self._stored

    @property
    def on_reduced_grid(self) -> tuple[str, ...]:
        """The waveform channels recorded at the cadence of the reduced waveforms.

        Each waveform stored as block means and, where the rule stores images
        by their dimensions, each image; ``SeedKnobs.waveform_on_reduced_grid``
        says which. Every other waveform is recorded at the tail cadence.
        """
        return self._on_reduced_grid

    @overload
    def __getitem__(self, index: int) -> str: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[str]: ...
    def __getitem__(self, index: int | slice) -> str | Sequence[str]:
        return self._addresses[index]

    def __len__(self) -> int:
        return len(self._addresses)

    def __iter__(self) -> Iterator[str]:
        return iter(self._addresses)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ChannelSet):
            return (
                self._addresses == other._addresses
                and self._waveforms == other._waveforms
                and self._left_out == other._left_out
                and self._stored == other._stored
            )
        if isinstance(other, list | tuple):
            return list(self._addresses) == list(other)
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"ChannelSet({list(self._addresses)!r}, waveforms={list(self._waveforms)!r})"


def resolve_channel_addresses(
    data_dir: Path | None = None, config_path: Path | None = None
) -> ChannelSet:
    """The addresses to record, in the order the simulator view lists them.

    The source is the ``channels`` list of the build's simulator view,
    ``addresses.json``, the file the virtual accelerator serves its namespace
    from, so the recorder covers precisely the facility's channels. The view's
    ``status`` list names the simulator's own model status channels and is not
    recorded. There is no fallback: a view that is missing or unreadable is
    refused, because the only channel set this service could pick on its own is
    one that is not this facility's, and an archive filled with those addresses
    under this facility's name is indistinguishable, later, from a real record
    of the facility.

    The set is partitioned by each channel's value type in the view's
    ``variables.json``: a ``waveform`` channel is recorded as a trace, every
    other channel as one number. A channel ``variables.json`` does not list —
    or a view with no ``variables.json`` at all — carries the default value
    type, which is a number.

    With ``config_path``, the archive's size rule is applied as the seed
    applies it, so the recorded history continues the seeded one: a waveform
    above ``va_archiver.waveform_max_elements`` is left out or recorded as
    block means, as ``va_archiver.waveform_oversize`` says, an image is
    recorded by its dimensions under ``va_archiver.waveform_reduce_images``,
    and one log line names each such channel with its size, the limit and
    the factors.

    Args:
        data_dir: The simulator view's directory; :data:`DEFAULT_DATA_DIR`
            when ``None``.
        config_path: The rendered ``config.yml`` whose ``va_archiver`` block
            states the size rule; ``None`` records every waveform whole.

    Raises:
        RecorderConfigError: if ``addresses.json`` cannot be read or holds no
            ``channels`` list of strings, or if ``variables.json`` is present
            but unreadable, or if the size rule in ``config_path`` is invalid
            or cannot store one of the view's waveforms.
    """
    root = Path(data_dir) if data_dir is not None else Path(DEFAULT_DATA_DIR)
    path = root / ADDRESSES_FILE
    try:
        view = SimulatorView.open(root)
    except (NoSimulatorView, OSError, ValueError) as exc:
        raise RecorderConfigError(
            f"cannot record: the simulator view's {ADDRESSES_FILE} ({path}) could not be "
            f"loaded: {exc}. `osprey build` writes it under build/data/simulator."
        ) from exc
    channels = view.document(ADDRESSES_FILE).get("channels")
    if not isinstance(channels, tuple) or not all(isinstance(c, str) for c in channels):
        raise RecorderConfigError(
            f"cannot record: the simulator view's {ADDRESSES_FILE} ({path}) holds no "
            f"`channels` list of addresses. Rebuild the project with `osprey build`."
        )
    addresses = list(view.channels())
    waveforms = _waveform_addresses(view, addresses, root)
    if config_path is None:
        return ChannelSet(addresses, waveforms)
    stored, left_out, slowed = _stored_waveforms(view, waveforms, config_path)
    return ChannelSet(
        addresses, waveforms, stored=stored, left_out=left_out, on_reduced_grid=slowed
    )


def _stored_waveforms(
    view: SimulatorView, waveforms: Sequence[str], config_path: Path
) -> tuple[dict[str, Any], list[str], list[str] | None]:
    """How the size rule stores each waveform, the ones it leaves out, the ones it slows.

    The last is ``None`` where the installed rule does not say (an
    osprey-connectors from before it could store an image by its dimensions):
    the slowed waveforms are then the reduced ones.

    The rule is the seed's own, ``SeedKnobs`` of the config's ``va_archiver``
    block, so the two writers of the archive cannot come to differ on it.
    """
    from osprey_connectors.simulation.archive import SeedKnobs

    stored: dict[str, Any] = {}
    left_out: list[str] = []
    slowed: list[str] | None = None
    try:
        knobs = SeedKnobs.from_config(_load_mapping(config_path))
        # An osprey-connectors from before the size rule has none to apply:
        # every waveform is recorded whole, as that seed stores it.
        if not hasattr(knobs, "stored_waveform"):
            return stored, left_out, slowed
        on_reduced_grid = getattr(knobs, "waveform_on_reduced_grid", None)
        if on_reduced_grid is not None:
            slowed = []
        for address in waveforms:
            shape = list(view.channel(address).shape or ())
            plan = knobs.stored_waveform(address, shape)
            note = knobs.waveform_note(address, shape)
            if note is not None:
                logger.info("%s", note)
            if plan is None:
                left_out.append(address)
            else:
                stored[address] = plan
                if on_reduced_grid is not None and slowed is not None and on_reduced_grid(plan):
                    slowed.append(address)
    except ValueError as exc:
        raise RecorderConfigError(
            f"cannot record: {config_path}: {exc}. Fix the build profile's `va_archiver` "
            "block and rebuild the project with `osprey build`."
        ) from exc
    return stored, left_out, slowed


def _waveform_addresses(view: SimulatorView, addresses: Sequence[str], root: Path) -> list[str]:
    """The ``addresses`` whose value type in ``variables.json`` is a waveform."""
    if not (root / VARIABLES_FILE).is_file():
        return []
    waveforms: list[str] = []
    try:
        # Parsed up front so a file without a channel list is refused here,
        # not read below as "this address is not listed".
        view.document(VARIABLES_FILE)["channels"]
        for address in addresses:
            try:
                channel = view.channel(address)
            except KeyError:
                continue
            if is_waveform(channel.value_type):
                waveforms.append(address)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RecorderConfigError(
            f"cannot record: the simulator view's {VARIABLES_FILE} ({root / VARIABLES_FILE}) "
            f"could not be read for the channels' value types: {exc}. "
            f"Rebuild the project with `osprey build`."
        ) from exc
    return waveforms


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _control_system_type(config: dict[str, Any], config_path: Path) -> str:
    """``control_system.type`` as written, or an error naming what is missing."""
    control_system = config.get("control_system")
    if not isinstance(control_system, dict):
        raise RecorderConfigError(
            f"{config_path} has no `control_system:` block; cannot tell what is being recorded"
        )
    return str(control_system.get("type", "")).strip()


def _recorded_target_is_virtual_accelerator(config: dict[str, Any], config_path: Path) -> bool:
    """Whether the machine the ``va`` target dials is this deployment's own simulator.

    **The archive belongs to the machine it records, and a model has no past.**
    This service samples the ``va`` target and nothing else, into the store
    that already holds the simulator's generated history. Two questions, both
    answered from the mounted config and neither re-derived here:

    1. **Did the deployment build a simulator?**
       :func:`~osprey_connectors.simulator.virtual_accelerator_port` — the
       same key the archive's attribution reads
       (:mod:`osprey_connectors.archive_targets`), so the store this recorder
       writes is a ``va`` archive exactly when something samples it.
    2. **Does the ``va`` target still land on it?** The endpoint is derived by
       :func:`~osprey_connectors.ipc.derive_endpoints` — the same
       resolver the roster's label and the target switch use — and judged by
       :func:`~osprey.mcp_server.control_system.target_eligibility.endpoint_is_virtual_accelerator`:
       loopback, on the port the deployment published. A ``va`` block whose
       gateways were moved off this host dials a real machine, whatever the
       deployment once stood up, and recording it into a synthesized past is
       the one thing an archive must never hold — so that answers ``False``,
       the direction every honesty predicate in this stack fails. A ``va``
       target served in process derives no endpoint at all: nothing on a
       network serves its channels to sample, so it answers ``False`` too.

    ``control_system.type`` plays no part: it names the machine a session
    starts on, and a deployment baselined on its stand-in or on the facility's
    machine still records the simulator it built.
    """
    if virtual_accelerator_port(config) is None:
        return False
    try:
        # The va block's unset gateway ports are filled from the mounted file,
        # not from whatever CONFIG_FILE the process environment names.
        derivation = derive_endpoints(config, TARGET_VA, config_path=str(config_path))
    except ValueError:
        return False
    return endpoint_is_virtual_accelerator(config, derivation.selected_endpoint())


def _load_mapping(config_path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise RecorderConfigError(f"cannot read {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise RecorderConfigError(f"{config_path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise RecorderConfigError(f"{config_path} does not contain a YAML mapping")
    return raw


def _subtree(config: dict[str, Any], prefix: tuple[str, ...], config_path: Path) -> dict[str, Any]:
    node: Any = config
    for key in prefix:
        node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            raise RecorderConfigError(
                f"{config_path} has no `{'.'.join(prefix)}:` block. The recorder reads its "
                f"store and its cadences from the profile's `va_archiver:` block; a project "
                f"without one has no archive to record into."
            )
    if not isinstance(node, dict):
        raise RecorderConfigError(f"{config_path}: `{'.'.join(prefix)}` is not a mapping")
    return node


def _login_block(
    connection: dict[str, Any], config_path: Path
) -> tuple[dict[str, Any], str | None]:
    """The block's ``auth:`` mapping and ``tls.ca_bundle``, checked by the shared reader.

    Each of ``source``, ``username`` and ``password_env`` stays required and is
    checked by the caller, so a missing one is named before the reader's own
    rules apply.
    """
    raw = connection.get("auth")
    auth = raw if isinstance(raw, dict) else {}
    for leaf in ("source", "username", "password_env"):
        _require(auth, leaf, _AUTH_PREFIX, config_path)
    try:
        settings = read_connection_settings(
            connection,
            where=".".join(_CONNECTION_PREFIX),
            logins=frozenset({"password"}),
            unsupported_because="the archive store takes a username and auth.password_env",
            extra_auth_keys=frozenset({"source"}),
        )
    except ValueError as exc:
        raise RecorderConfigError(f"{config_path}: {exc}") from exc
    ca_bundle = str(settings.ca_bundle) if settings.ca_bundle is not None else None
    return auth, ca_bundle


def _require(block: dict[str, Any], key: str, prefix: tuple[str, ...], config_path: Path) -> Any:
    value = block.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise RecorderConfigError(
            f"{config_path}: `{'.'.join((*prefix, key))}` is missing or empty"
        )
    return value


def _int_key(block: dict[str, Any], key: str, prefix: tuple[str, ...], config_path: Path) -> int:
    return _as_int(_require(block, key, prefix, config_path), key, prefix, config_path)


def _as_int(value: Any, key: str, prefix: tuple[str, ...], config_path: Path) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RecorderConfigError(
            f"{config_path}: `{'.'.join((*prefix, key))}` must be an integer, got {value!r}"
        ) from exc
    if parsed <= 0:
        raise RecorderConfigError(
            f"{config_path}: `{'.'.join((*prefix, key))}` must be positive, got {parsed}"
        )
    return parsed
