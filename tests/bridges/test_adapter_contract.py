"""The contract every chat adapter's config and ops class keeps with the engine.

Each adapter has its own suite for what is particular to it (its credentials, its wire
format, its client). What is asserted here is the part that must read the same for all
of them: the ``CoreConfig`` projection, the startup and boot requires, the mentions
switch, the stop on a signal, and the ``ChannelOps`` conformance. One table row per
adapter; an adapter that adds a startup variable adds it to its own suite's
``COMPLETE_ENV``, which this table reads.
"""

import dataclasses
import inspect
import os
import signal
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from osprey.bridges.core import ChannelOps, CoreConfig, RoomRoster
from osprey.bridges.google_chat import GoogleChatBridgeConfig
from osprey.bridges.google_chat import __main__ as google_chat_main
from osprey.bridges.google_chat import ops as google_chat_ops
from osprey.bridges.google_chat import require_boot as google_chat_require_boot
from osprey.bridges.google_chat.ops import GoogleChatOps
from osprey.bridges.nextcloud_talk import NextcloudBridgeConfig
from osprey.bridges.nextcloud_talk import __main__ as nextcloud_main
from osprey.bridges.nextcloud_talk import ops as nextcloud_ops
from osprey.bridges.nextcloud_talk.ops import NextcloudTalkOps
from osprey.bridges.slack import SlackBridgeConfig
from osprey.bridges.slack import __main__ as slack_main
from osprey.bridges.slack import ops as slack_ops
from osprey.bridges.slack import require_boot as slack_require_boot
from osprey.bridges.slack.ops import SlackOps
from osprey.bridges.teams import TeamsBridgeConfig
from osprey.bridges.teams import __main__ as teams_main
from osprey.bridges.teams import ops as teams_ops
from osprey.bridges.teams import require_boot as teams_require_boot
from osprey.bridges.teams.ops import TeamsOps
from osprey.port_layout import default_port
from tests.bridges.google_chat.test_config import COMPLETE_ENV as GOOGLE_CHAT_ENV
from tests.bridges.google_chat.test_ops_conformance import make_ops as google_chat_make_ops
from tests.bridges.nextcloud.test_config import COMPLETE_ENV as NEXTCLOUD_ENV
from tests.bridges.nextcloud.test_ops_conformance import _ops as nextcloud_make_ops
from tests.bridges.slack._posting import make_ops as slack_make_ops
from tests.bridges.slack.test_config import COMPLETE_ENV as SLACK_ENV
from tests.bridges.teams._posting import make_ops as teams_make_ops
from tests.bridges.teams.test_config import COMPLETE_ENV as TEAMS_ENV
from tests.bridges.test_ports import PROTOCOL_MEMBERS


@dataclass(frozen=True)
class Adapter:
    """One chat adapter, as far as the shared contract needs to know it."""

    name: str
    config: type
    #: The fully-configured deployment: every value ``require_startup()`` insists on.
    env: Mapping[str, str]
    mentions_var: str
    ops: type
    #: The adapter's boot check, when it renders bare ``${VAR}`` URLs in compose.
    require_boot: Callable[[Any], None] | None = None
    #: A fully injected ops instance, built the way the adapter's own suite builds it.
    build_ops: Callable[[], Any] = dataclasses.field(kw_only=True)
    #: The adapter's ``ops`` module, which holds its ``_static_*`` type-check seams.
    ops_module: Any = dataclasses.field(kw_only=True)
    #: The adapter's ``__main__``, the container's command.
    main_module: Any = dataclasses.field(kw_only=True)
    #: Whether the adapter's ``ops`` module spells its ``RoomRoster`` type-check seam
    #: ``_static_room_conformance`` (slack's seam is ``_static_room_roster``, pinned in its own suite).
    room_roster: bool = dataclasses.field(default=False, kw_only=True)

    def complete(self, **overrides: str) -> dict[str, str]:
        """A complete env with `overrides` applied (an empty value means "unset")."""
        return {**self.env, **overrides}

    def bootable(self, **overrides: str) -> dict[str, str]:
        """A complete env that also carries the two URLs ``require_boot`` checks."""
        return {**self.env, **BOOT_URL_ENV, **overrides}


TEAMS = Adapter(
    "teams",
    TeamsBridgeConfig,
    TEAMS_ENV,
    "TEAMS_MENTIONS",
    TeamsOps,
    teams_require_boot,
    build_ops=lambda: teams_make_ops()[0],
    ops_module=teams_ops,
    main_module=teams_main,
    room_roster=True,
)
GOOGLE_CHAT = Adapter(
    "google_chat",
    GoogleChatBridgeConfig,
    GOOGLE_CHAT_ENV,
    "GCHAT_MENTIONS",
    GoogleChatOps,
    google_chat_require_boot,
    build_ops=lambda: google_chat_make_ops()[0],
    ops_module=google_chat_ops,
    main_module=google_chat_main,
    room_roster=True,
)
NEXTCLOUD = Adapter(
    "nextcloud",
    NextcloudBridgeConfig,
    NEXTCLOUD_ENV,
    "NEXTCLOUD_MENTIONS",
    NextcloudTalkOps,
    build_ops=nextcloud_make_ops,
    ops_module=nextcloud_ops,
    main_module=nextcloud_main,
    room_roster=True,
)
SLACK = Adapter(
    "slack",
    SlackBridgeConfig,
    SLACK_ENV,
    "SLACK_MENTIONS",
    SlackOps,
    slack_require_boot,
    build_ops=lambda: slack_make_ops()[0],
    ops_module=slack_ops,
    main_module=slack_main,
)

ADAPTERS = (TEAMS, GOOGLE_CHAT, NEXTCLOUD, SLACK)
BOOTED = tuple(adapter for adapter in ADAPTERS if adapter.require_boot is not None)
ROOM_ROSTERS = tuple(adapter for adapter in ADAPTERS if adapter.room_roster)

# What require_boot checks on top of require_startup. Bare in compose, so an unset one
# arrives as "" and no code default ever replaces it.
BOOT_URL_ENV = {
    "DISPATCHER_URL": "http://dispatcher:10010",
    "WORKER_URL": "http://worker:10011",
}


def adapter_id(adapter: Adapter) -> str:
    return adapter.name


def per_adapter(adapters: tuple[Adapter, ...], values: Callable[[Adapter], list[Any]]) -> list[Any]:
    """``(adapter, value)`` params for every value each adapter is checked against."""
    return [
        pytest.param(adapter, value, id=f"{adapter.name}-{value}")
        for adapter in adapters
        for value in values(adapter)
    ]


# --- CoreConfig is composed, not subclassed --------------------------------


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_core_is_a_composed_projection_not_a_base_class(adapter):
    cfg = adapter.config.from_env(adapter.complete())
    assert isinstance(cfg.core, CoreConfig)
    assert not isinstance(cfg, CoreConfig)
    assert CoreConfig not in type(cfg).__mro__


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_neutral_vars_are_delegated_to_core_config(adapter):
    cfg = adapter.config.from_env(
        adapter.complete(
            DISPATCHER_URL="http://disp:10010/",
            WORKER_URL="http://work:10011/",
            POLL_INTERVAL="0.5",
            DEDUP_PATH="/data/adapter_dedup.json",
        )
    )
    assert cfg.core.dispatcher_url == "http://disp:10010"
    assert cfg.core.worker_url == "http://work:10011"
    assert cfg.core.event_dispatcher_token == "disp-token"
    assert cfg.core.dispatch_worker_token == "work-token"
    assert cfg.core.trigger == adapter.env["DISPATCH_TRIGGER"]
    assert cfg.core.poll_interval == 0.5
    assert cfg.core.dedup_path == "/data/adapter_dedup.json"


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_config_is_immutable(adapter):
    # One instance is shared by the receive loop or room threads, the ChannelOps
    # instance and the drain thread; build variants with dataclasses.replace instead.
    cfg = adapter.config.from_env(adapter.complete())
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.mentions = False
    assert dataclasses.replace(cfg, mentions=False).mentions is False


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_from_env_applies_no_trigger_default(adapter):
    # The trigger default belongs to the deployment surface (rendered as
    # DISPATCH_TRIGGER in the compose template). If from_env defaulted it, a
    # hand-rolled deployment would silently dispatch to a trigger nobody chose and
    # require_startup could never catch the omission.
    assert adapter.config.from_env({}).core.trigger == ""
    assert adapter.config.from_env(adapter.complete(DISPATCH_TRIGGER="")).core.trigger == ""
    assert adapter.config().core.trigger == ""


# --- require_startup ---------------------------------------------------------


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_require_startup_passes_on_a_complete_config(adapter):
    adapter.config.from_env(adapter.complete()).require_startup()  # no raise


@pytest.mark.parametrize(("adapter", "name"), per_adapter(ADAPTERS, lambda a: sorted(a.env)))
def test_require_startup_names_each_missing_var(adapter, name):
    cfg = adapter.config.from_env(adapter.complete(**{name: ""}))
    with pytest.raises(ValueError, match=name) as excinfo:
        cfg.require_startup()
    # Only the one that is actually missing is reported.
    others = [other for other in adapter.env if other != name]
    assert not [other for other in others if other in str(excinfo.value)]


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_require_startup_lists_every_missing_var_in_one_raise(adapter):
    # A wholly unconfigured process must not need one restart per variable to learn
    # what it is missing.
    with pytest.raises(ValueError) as excinfo:
        adapter.config.from_env({}).require_startup()
    message = str(excinfo.value)
    assert message.startswith("missing required config: ")
    for name in adapter.env:
        assert name in message


# --- require_boot: the bare-${VAR} compose trap ------------------------------


@pytest.mark.parametrize("adapter", BOOTED, ids=adapter_id)
def test_require_boot_passes_when_the_urls_are_set(adapter):
    adapter.require_boot(adapter.config.from_env(adapter.bootable()))  # no raise


@pytest.mark.parametrize(("adapter", "name"), per_adapter(BOOTED, lambda a: sorted(BOOT_URL_ENV)))
def test_require_boot_rejects_a_url_that_rendered_empty(adapter, name):
    # An unset bare ${DISPATCHER_URL} in compose reaches the process as "", not as an
    # absent key, so CoreConfig.from_env's localhost fallback never fires. Left
    # unchecked the bridge would POST to a protocol-less URL forever.
    cfg = adapter.config.from_env(adapter.bootable(**{name: ""}))
    with pytest.raises(ValueError, match=name):
        adapter.require_boot(cfg)


@pytest.mark.parametrize("adapter", BOOTED, ids=adapter_id)
def test_require_boot_names_env_vars_not_field_names(adapter):
    cfg = adapter.config.from_env(adapter.bootable(DISPATCHER_URL="", WORKER_URL=""))
    with pytest.raises(ValueError) as excinfo:
        adapter.require_boot(cfg)
    message = str(excinfo.value)
    assert "DISPATCHER_URL" in message
    assert "WORKER_URL" in message
    # The engine's own check reports field names; the abort has to be diagnosable
    # from the container log, where only the env spelling exists.
    assert "dispatcher_url" not in message
    assert "worker_url" not in message


@pytest.mark.parametrize("adapter", BOOTED, ids=adapter_id)
def test_require_boot_reports_the_startup_vars_before_the_urls(adapter):
    # require_startup runs first, so a wholly unconfigured process is told about its
    # credentials rather than only about two URLs it never set either.
    with pytest.raises(ValueError) as excinfo:
        adapter.require_boot(adapter.config.from_env({}))
    first_credential = next(iter(adapter.env))
    assert first_credential in str(excinfo.value)


@pytest.mark.parametrize("adapter", BOOTED, ids=adapter_id)
def test_require_startup_does_not_cover_the_urls(adapter):
    # The split is deliberate: require_startup is the credentials check and
    # require_boot adds the compose-trap check on top.
    cfg = adapter.config.from_env(adapter.complete(DISPATCHER_URL=""))
    cfg.require_startup()  # no raise
    with pytest.raises(ValueError, match="DISPATCHER_URL"):
        adapter.require_boot(cfg)


@pytest.mark.parametrize("adapter", BOOTED, ids=adapter_id)
def test_absent_url_vars_still_fall_back_to_the_code_defaults(adapter):
    # Only the *empty* render is the trap. A deployment that never mentions the URLs
    # at all is the local-dev shape CoreConfig's defaults exist for, and require_boot
    # must not break it.
    cfg = adapter.config.from_env(adapter.complete())
    assert (cfg.core.dispatcher_url, cfg.core.worker_url) == (
        f"http://localhost:{default_port('dispatcher')}",
        f"http://localhost:{default_port('worker', 1)}",
    )
    adapter.require_boot(cfg)  # no raise


# --- the stop ----------------------------------------------------------------


@pytest.mark.usefixtures("_restore_signal_handlers")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=lambda sig: sig.name)
@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_a_signal_sets_the_stop_event_the_bridge_runs_on(adapter, sig, monkeypatch):
    # Compose stops the container with SIGTERM. A bridge that does not hear it keeps
    # taking messages until it is killed.
    wiring = SimpleNamespace(stop=threading.Event())
    before = signal.getsignal(sig)
    stopped = []

    def run(running):
        handler = signal.getsignal(sig)
        assert handler is not before
        handler(sig, None)
        stopped.append(running.stop.is_set())

    monkeypatch.setattr(os, "environ", adapter.bootable())
    monkeypatch.setattr(adapter.main_module, "build_wiring", lambda _cfg: wiring)
    monkeypatch.setattr(adapter.main_module, "run", run)
    adapter.main_module.main()

    assert stopped == [True]


# --- mentions ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("adapter", "env"), per_adapter(ADAPTERS, lambda a: [{}, {a.mentions_var: ""}])
)
def test_mentions_default_on_when_unset_or_empty(adapter, env):
    assert adapter.config.from_env(adapter.complete(**env)).mentions is True


@pytest.mark.parametrize(
    ("adapter", "raw"), per_adapter(ADAPTERS, lambda a: ["false", "0", "no", "off", "ture"])
)
def test_mentions_turn_off_for_a_false_spelling(adapter, raw):
    cfg = adapter.config.from_env(adapter.complete(**{adapter.mentions_var: raw}))
    assert cfg.mentions is False


@pytest.mark.parametrize(
    ("adapter", "raw"),
    [
        *per_adapter(ADAPTERS, lambda a: ["true", "1", "yes", "on"]),
        # Case and surrounding whitespace do not matter.
        pytest.param(NEXTCLOUD, " TRUE ", id="nextcloud- TRUE "),
    ],
)
def test_mentions_stay_on_for_a_true_spelling(adapter, raw):
    cfg = adapter.config.from_env(adapter.complete(**{adapter.mentions_var: raw}))
    assert cfg.mentions is True


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_mentions_are_not_a_startup_requirement(adapter):
    assert adapter.mentions_var not in adapter.env
    adapter.config.from_env(adapter.complete(**{adapter.mentions_var: "false"})).require_startup()
    adapter.config.from_env(adapter.complete()).require_startup()  # no raise


# --- ChannelOps signatures ---------------------------------------------------


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_every_member_signature_matches_the_protocol(adapter):
    """Parameter names, order, and count, member by member.

    ``isinstance`` cannot see any of this, and a mismatch is not a type error the engine
    would notice until it called the member in production — the retry drain's members in
    particular may not run for hours. The canonical member list is imported from the
    core seam's own suite, so a member added to the protocol fails here too.
    """
    for name in PROTOCOL_MEMBERS:
        expected = inspect.signature(getattr(ChannelOps, name))
        actual = inspect.signature(getattr(adapter.ops, name))
        assert list(actual.parameters) == list(expected.parameters), name


@pytest.mark.parametrize("adapter", ADAPTERS, ids=adapter_id)
def test_static_conformance_helper_is_the_type_check_seam(adapter):
    """Present, and an identity — the assertion mypy makes is the point of it.

    Guards against ``ops._static_conformance`` being deleted as apparently-unused code:
    without it nothing would check the full signatures statically, since the runtime
    protocol check does not.
    """
    ops = adapter.build_ops()
    assert adapter.ops_module._static_conformance(ops) is ops


# --- the optional RoomRoster seam -------------------------------------------


@pytest.mark.parametrize("adapter", ROOM_ROSTERS, ids=adapter_id)
def test_the_adapter_satisfies_the_room_roster_protocol(adapter):
    # RoomRoster is @runtime_checkable: the engine detects the seam with isinstance.
    assert isinstance(adapter.build_ops(), RoomRoster)


@pytest.mark.parametrize("adapter", ROOM_ROSTERS, ids=adapter_id)
def test_static_room_conformance_helper_is_the_type_check_seam(adapter):
    """The same guard for the optional room-roster seam."""
    ops = adapter.build_ops()
    assert adapter.ops_module._static_room_conformance(ops) is ops
