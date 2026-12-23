"""The published machine kind: one reader in the package, one in the hook twin.

C-KIND: the controls server publishes ``target_kind`` per target in its
report, and :func:`osprey_connectors.types.published_target_kind` reads it
back. The stdlib-only hook restates that reader; both are driven here over the
same report fixtures, so a ``standin`` reads ``rehearsal`` on one side exactly
when it does on the other.

The round trip at the bottom starts at the writer: ``target_display_metadata``
decides the kind with the predicate that picks the label, the report writer's
normalizer keeps the key, and both readers read it off disk.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

import osprey.templates.claude_code.claude.hooks.osprey_target_state as reader
from osprey.mcp_server.control_system import target_state
from osprey.mcp_server.control_system.connector_host_manager import target_display_metadata
from osprey_connectors import posture_store
from osprey_connectors.types import RETIRED_CONTROL_SYSTEM_TYPES, published_target_kind
from osprey_connectors.write_target import KIND_BANNERS
from tests.mcp_server.test_control_target_roster import standin_config

#: A PID no test host runs.
DEAD_PID = 2_147_483_646

#: PID 1 is alive on every host this suite runs on.
INIT_PID = 1

_REHEARSAL = {"standin": {"target_kind": "rehearsal"}}

#: (id, reports as (pid, payload-or-raw-text), expected kind of ``standin``).
#: ``None`` as the pid means this test process, which is alive.
REPORT_FIXTURES: list[tuple[str, list[tuple[int | None, Any]], str]] = [
    ("standin", [(None, {"targets": _REHEARSAL})], "rehearsal"),
    ("standin-elsewhere", [(None, {"targets": {"standin": {"target_kind": "real"}}})], "real"),
    ("no-report", [], "real"),
    # A label that claims the rehearsal is display text, not a kind (C-KIND).
    ("no-key", [(None, {"targets": {"standin": {"label": "Rehearsal — nothing moves"}}})], "real"),
    ("dead-server", [(DEAD_PID, {"targets": _REHEARSAL})], "real"),
    ("odd-value", [(None, {"targets": {"standin": {"target_kind": "Rehearsal"}}})], "real"),
    ("meta-not-object", [(None, {"targets": {"standin": "rehearsal"}})], "real"),
    ("targets-not-object", [(None, {"targets": ["standin"]})], "real"),
    ("corrupt-report", [(None, "{not json")], "real"),
    (
        "first-live-with-targets-wins",
        [
            (INIT_PID, {"targets": {}}),
            (DEAD_PID, {"targets": {"standin": {"target_kind": "real"}}}),
            (None, {"targets": _REHEARSAL}),
        ],
        "rehearsal",
    ),
    (
        "name-order-decides",
        [
            (INIT_PID, {"targets": {"standin": {"target_kind": "real"}}}),
            (None, {"targets": _REHEARSAL}),
        ],
        "real",
    ),
]


def _write_reports(directory: Path, reports: list[tuple[int | None, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for pid, payload in reports:
        pid = os.getpid() if pid is None else pid
        text = payload if isinstance(payload, str) else json.dumps({"server_pid": pid, **payload})
        (directory / f"server_{pid}.json").write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("reports", "expected"),
    [(reports, expected) for _, reports, expected in REPORT_FIXTURES],
    ids=[fixture_id for fixture_id, _, _ in REPORT_FIXTURES],
)
def test_both_readers_agree_over_the_report_fixtures(tmp_path, reports, expected):
    _write_reports(tmp_path, reports)

    package = published_target_kind("standin", state_dir=tmp_path)
    twin = reader.published_target_kind("standin", state_dir=str(tmp_path))

    assert package == twin == expected


@pytest.mark.parametrize(("target", "kind"), [("live", "real"), ("va", "virtual"), ("x", "real")])
def test_no_report_makes_any_other_target_a_rehearsal(tmp_path, target, kind):
    _write_reports(tmp_path, [(None, {"targets": {target: {"target_kind": "rehearsal"}}})])

    assert published_target_kind(target, state_dir=tmp_path) == kind
    assert reader.published_target_kind(target, state_dir=str(tmp_path)) == kind


def test_both_readers_resolve_the_same_directory_by_default(tmp_path, monkeypatch):
    """With no ``state_dir``, both read the bound control-context directory."""
    monkeypatch.setenv(posture_store.CONTROL_CONTEXT_DIR_ENV_VAR, str(tmp_path))
    _write_reports(tmp_path, [(None, {"targets": _REHEARSAL})])

    assert published_target_kind("standin") == reader.published_target_kind("standin")
    assert reader.published_target_kind("standin") == "rehearsal"


def test_the_name_tables_match():
    assert reader._KINDS_BY_NAME == {
        target: posture_store.target_kind_by_name(
            {"type": "epics", "connector": {"standin": {}}}, target
        )
        for target in ("live", "standin", "va")
    }
    assert reader._KINDS_BY_NAME["standin"] == "real"
    assert "published_target_kind" in reader.__all__


@pytest.mark.parametrize("retired", ["live_standin", "mock"])
@pytest.mark.parametrize("target", ["live", "standin", "va"])
def test_a_retired_connector_block_resolves_no_target_on_either_side(retired, target):
    """A section still carrying a block under a retired type name resolves no
    target: the package's ``resolve_target`` raises, and the twin agrees."""
    section = {"type": "epics", "connector": {"epics": {"host": "x"}, retired: {"host": "y"}}}

    assert posture_store.target_kind_by_name(section, target) is None
    assert reader.target_kind_by_name(section, target) is None
    assert reader.target_type(section, target) is None


def test_the_retired_type_names_match():
    assert set(reader.RETIRED_CONTROL_SYSTEM_TYPES) == set(RETIRED_CONTROL_SYSTEM_TYPES)


# -- round trip: the server writes, both readers read ------------------------


@pytest.fixture
def report_dir(tmp_path, monkeypatch) -> Path:
    """The writer's and both readers' state directory, bound to one path."""
    directory = tmp_path / "state"
    monkeypatch.setenv(posture_store.CONTROL_CONTEXT_DIR_ENV_VAR, str(directory))
    return directory


@pytest.mark.parametrize(
    ("config_kwargs", "expected"),
    [
        ({}, "rehearsal"),
        ({"standin_port": None}, "real"),
        ({"gateway_host": "gateway.example.org"}, "real"),
    ],
    ids=["deployed-standin", "no-standin-deployed", "standin-off-loopback"],
)
def test_a_round_trip_keeps_the_key(report_dir, config_kwargs, expected):
    config = standin_config(**config_kwargs)
    metadata = target_display_metadata(config)
    assert metadata["standin"]["target_kind"] == expected
    assert metadata["va"]["target_kind"] == "virtual"
    assert metadata["live"]["target_kind"] == "real"
    # The label is the kind's banner (D4), so the two cannot disagree.
    for target in ("live", "standin", "va"):
        assert metadata[target]["label"] == KIND_BANNERS[metadata[target]["target_kind"]]
    assert (metadata["standin"]["label"] == "Rehearsal — nothing moves") is (
        expected == "rehearsal"
    )

    target_state.write_server_record(metadata)

    written = json.loads(target_state.report_file_path().read_text(encoding="utf-8"))
    assert written["targets"]["standin"]["target_kind"] == expected
    assert published_target_kind("standin") == expected
    assert reader.published_target_kind("standin") == expected
    assert reader.published_target_kind("standin", state_dir=str(report_dir)) == expected


# -- no report: both readers fall back to the configuration -----------------

#: Sentinel for "this process has no readable configuration".
NO_CONFIG = object()


@pytest.fixture(autouse=True)
def config_of_this_process(monkeypatch):
    """Pin the configuration each reader falls back to; by default there is none.

    The package's reader loads it through ``osprey_connectors.config.load_config``,
    the hook's through ``load_osprey_config``, which answers ``{}`` on any
    failure. Without the pin, a config another test cached in the same worker
    would decide the no-report fixtures above.
    """

    def pin(config: Any) -> None:
        def package_load(*_args: Any, **_kwargs: Any) -> Any:
            if config is NO_CONFIG:
                raise FileNotFoundError("no config.yml")
            return config

        monkeypatch.setattr("osprey_connectors.config.load_config", package_load)
        monkeypatch.setattr(
            reader, "load_osprey_config", lambda *_a, **_k: {} if config is NO_CONFIG else config
        )

    pin(NO_CONFIG)
    return pin


#: (id, configuration or NO_CONFIG, report targets or None, target, expected kind).
CONFIG_FIXTURES: list[tuple[str, Any, dict[str, Any] | None, str, str]] = [
    ("own-standin-no-report", standin_config(), None, "standin", "rehearsal"),
    (
        "own-standin-report-says-real",
        standin_config(),
        {"standin": {"target_kind": "real"}},
        "standin",
        "real",
    ),
    (
        "foreign-endpoint-no-report",
        standin_config(gateway_host="gateway.example.org"),
        None,
        "standin",
        "real",
    ),
    (
        "foreign-endpoint-report-says-rehearsal",
        standin_config(gateway_host="gateway.example.org"),
        _REHEARSAL,
        "standin",
        "rehearsal",
    ),
    ("port-mismatch", standin_config(gateway_port=5099), None, "standin", "real"),
    ("no-standin-deployed", standin_config(standin_port=None), None, "standin", "real"),
    ("split-rows-one-off-port", standin_config(write_port=5099), None, "standin", "real"),
    ("loopback-address", standin_config(gateway_host="127.0.0.1"), None, "standin", "rehearsal"),
    ("port-as-text", standin_config(standin_port="5074 "), None, "standin", "rehearsal"),
    ("port-as-bool", standin_config(standin_port=True), None, "standin", "real"),
    ("no-config", NO_CONFIG, None, "standin", "real"),
    ("empty-config", {}, None, "standin", "real"),
    ("va-by-name", standin_config(), None, "va", "virtual"),
    ("live-by-name", standin_config(), None, "live", "real"),
]


@pytest.mark.parametrize(
    ("config", "targets", "target", "expected"),
    [fixture[1:] for fixture in CONFIG_FIXTURES],
    ids=[fixture[0] for fixture in CONFIG_FIXTURES],
)
def test_both_readers_agree_over_the_configurations(
    tmp_path, config_of_this_process, config, targets, target, expected
):
    """One kind for every reader: where no live report names the stand-in, the
    hook decides from the configuration by the rule ``target_kind`` uses."""
    config_of_this_process(config)
    if targets is not None:
        _write_reports(tmp_path, [(None, {"targets": targets})])

    package = published_target_kind(target, state_dir=tmp_path)
    twin = reader.published_target_kind(target, state_dir=str(tmp_path))

    assert package == twin == expected


def test_the_hook_reads_the_configuration_a_caller_hands_it(tmp_path):
    """A caller that already loaded the config passes it, and that one decides."""
    kind = reader.published_target_kind
    assert kind("standin", state_dir=str(tmp_path), config=standin_config()) == "rehearsal"
    assert kind("standin", state_dir=str(tmp_path), config={}) == "real"
