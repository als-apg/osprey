"""Tests for the ``_inject_dispatch`` build step in ``osprey.cli.build_cmd``.

Covers the four responsibilities of the dispatch-injection step: resolving and
copying the triggers file (bundled preset name or profile-relative path),
copying the bundled event_dispatcher + dispatch_worker compose templates,
writing the ``services.*`` config + registering both in ``deployed_services``
(additively), and raising on an unresolvable triggers name.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from osprey.cli.build_cmd import _inject_dispatch
from osprey.cli.build_profile import DispatchConfig
from osprey_connectors.errors import BuildProfileError
from osprey_facility.validate import FACILITY_HEADER


def _write_config(project_path: Path, *, facility: dict | None = None) -> None:
    """Write a minimal config.yml with a pre-existing deployed service."""
    yaml = YAML()
    config: dict = {
        "deployed_services": ["postgresql"],
        "services": {"postgresql": {}},
    }
    if facility is not None:
        config["facility"] = facility
    yaml.dump(config, project_path / "config.yml")


def _read_config(project_path: Path) -> dict:
    """Reload config.yml as a plain dict."""
    yaml = YAML()
    return yaml.load(project_path / "config.yml")


def _dispatch(**overrides: object) -> DispatchConfig:
    """Build a DispatchConfig with sensible defaults overridable per-test."""
    base: dict = {
        "triggers": "tutorial_triggers.yml",
        "worker_count": 1,
        "workspace_mode": "isolated",
        "max_concurrent_runs": 2,
        "max_queue_depth": 50,
        "dispatcher_port": 8020,
        "worker_port_base": 9190,
        "timeout_sec": 300,
        "channel_strip_prefix": "ERF:",
    }
    base.update(overrides)
    return DispatchConfig(**base)  # type: ignore[arg-type]


def test_inject_dispatch_bundled_triggers(tmp_path: Path) -> None:
    """A bundled triggers name resolves from the presets dir; full injection."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"  # empty — forces bundled resolution
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(_dispatch(), profile_dir=profile_dir, project_path=project_path)

    # Triggers copied from bundled preset.
    triggers = project_path / "triggers.yml"
    assert triggers.is_file()
    assert "hello-dispatch" in triggers.read_text(encoding="utf-8")

    # Compose templates copied, plus the shared Dockerfile (used to build the
    # local dispatch image on `osprey up`).
    assert (project_path / "services" / "event_dispatcher" / "docker-compose.yml.j2").is_file()
    assert (project_path / "services" / "dispatch_worker" / "docker-compose.yml.j2").is_file()
    assert (project_path / "services" / "event_dispatcher" / "Dockerfile").is_file()

    # Config entries written with the correct contract.
    config = _read_config(project_path)
    ed = config["services"]["event_dispatcher"]
    assert ed["port"] == 8020
    assert ed["channel_strip_prefix"] == "ERF:"
    assert ed["path"] == "./services/event_dispatcher"
    # No pinned image: the service builds the project's local image (the compose
    # template defaults to ``<project>-dispatch:local`` + a ``build:`` section).
    assert "image" not in ed

    dw = config["services"]["dispatch_worker"]
    assert dw["worker_count"] == 1
    assert dw["workspace_mode"] == "isolated"
    assert dw["worker_port_base"] == 9190
    assert dw["timeout_sec"] == 300
    assert dw["path"] == "./services/dispatch_worker"
    assert "image" not in dw

    # deployed_services is additive — keeps postgresql, adds both dispatch services.
    deployed = [str(s) for s in config["deployed_services"]]
    assert "postgresql" in deployed
    assert "event_dispatcher" in deployed
    assert "dispatch_worker" in deployed


def test_inject_dispatch_profile_relative_triggers(tmp_path: Path) -> None:
    """A profile-relative triggers file takes precedence and is copied."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "triggers.yml").write_text("triggers:\n  - name: local-only\n", encoding="utf-8")
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(triggers="triggers.yml"),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    triggers = project_path / "triggers.yml"
    assert triggers.is_file()
    assert "local-only" in triggers.read_text(encoding="utf-8")


def test_inject_dispatch_unresolvable_triggers_raises(tmp_path: Path) -> None:
    """An unresolvable triggers name raises BuildProfileError."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    _write_config(project_path)

    with pytest.raises(BuildProfileError, match="dispatch.triggers not found"):
        _inject_dispatch(
            _dispatch(triggers="does-not-exist.yml"),
            profile_dir=profile_dir,
            project_path=project_path,
        )


def test_inject_dispatch_propagates_inactivity_sec(tmp_path: Path) -> None:
    """A dispatch.inactivity_sec lands in services.dispatch_worker so the compose
    template can render DISPATCH_INACTIVITY_SEC for the worker (mirrors timeout_sec)."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"  # empty — forces bundled resolution
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(inactivity_sec=45),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    dw = _read_config(project_path)["services"]["dispatch_worker"]
    assert dw["inactivity_sec"] == 45


def test_inject_dispatch_propagates_max_turns(tmp_path: Path) -> None:
    """A dispatch.max_turns lands in services.dispatch_worker so the compose
    template can render DISPATCH_MAX_TURNS beside the two clock budgets."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"  # empty — forces bundled resolution
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(max_turns=60),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    dw = _read_config(project_path)["services"]["dispatch_worker"]
    assert dw["max_turns"] == 60


def test_inject_dispatch_propagates_pool_limits(tmp_path: Path) -> None:
    """A non-default dispatch.max_concurrent_runs/max_queue_depth lands in triggers.yml.

    The dispatcher reads pool limits from triggers.yml at runtime, while the
    build profile validates them on DispatchConfig — so the copied triggers.yml
    must be patched to the preset's values, not keep the bundled defaults.
    """
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"  # empty — forces bundled resolution
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(max_concurrent_runs=7, max_queue_depth=33),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    yaml = YAML()
    triggers_doc = yaml.load(project_path / "triggers.yml")

    assert triggers_doc["dispatcher"]["max_concurrent_runs"] == 7
    assert triggers_doc["dispatcher"]["max_queue_depth"] == 33
    # dispatch_target (and the triggers themselves) are preserved by the patch.
    assert triggers_doc["dispatcher"]["dispatch_target"]
    assert any(t["name"] == "hello-dispatch" for t in triggers_doc["triggers"])


def test_inject_dispatch_records_the_profiles_worker_port_stride(tmp_path: Path) -> None:
    """A widened dispatch.worker_port_stride reaches the worker's service config.

    Host mode is the only mode that publishes worker ports at all, and the
    stride is recorded rather than hardcoded so the compose render and the
    host-port preflight derive worker `i` from one declared rule. The routing
    address the injector writes into triggers.yml is worker 1's, so it moves
    with the base and not with the stride.
    """
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"  # empty — forces bundled resolution
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(network="host", worker_count=3, worker_port_stride=10),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    dw = _read_config(project_path)["services"]["dispatch_worker"]
    assert dw["worker_port_stride"] == 10
    assert dw["worker_port_base"] == 9190

    yaml = YAML()
    triggers_doc = yaml.load(project_path / "triggers.yml")
    assert triggers_doc["dispatcher"]["dispatch_target"] == "http://localhost:9190"


def test_inject_dispatch_omits_the_stride_on_the_compose_bridge(tmp_path: Path) -> None:
    """Bridge-mode workers publish nothing on the host, so no stride is recorded.

    Each bridge worker owns a network namespace and listens on the base port
    inside it. Writing the key here would put a number in config.yml that names
    no host port at all.
    """
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"  # empty — forces bundled resolution
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(worker_count=3, worker_port_stride=10),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    dw = _read_config(project_path)["services"]["dispatch_worker"]
    assert "worker_port_stride" not in dw


def test_inject_dispatch_writes_the_env_axis_into_both_halves(tmp_path: Path) -> None:
    """One profile knob, both service blocks.

    The pair is two containers of one feature: a name the dispatcher is handed
    and the worker is not would let a trigger see a value the run acting on it
    cannot reach. That is why the axis is declared once, on ``dispatch:``, and
    why authoring it on either half is refused.
    """
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(env=["EPICS_CA_ADDR_LIST", "EPICS_CA_NAME_SERVERS"]),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    services = _read_config(project_path)["services"]
    names = ["EPICS_CA_ADDR_LIST", "EPICS_CA_NAME_SERVERS"]
    assert list(services["event_dispatcher"]["env"]) == names
    assert list(services["dispatch_worker"]["env"]) == names


_CA_TRIGGERS = """\
dispatcher:
  dispatch_target: http://dispatch-worker-1:9190
triggers:
  - name: beam-lost
    source: epics_ca
    source_config: {pv: "SR:BEAM:CURRENT", threshold: 1.0, edge: falling}
    action: {prompt: "Beam was lost."}
  - name: ask
    source: webhook
    action: {prompt: "Answer."}
"""

_CA_SEARCH = ["EPICS_CA_ADDR_LIST", "EPICS_CA_AUTO_ADDR_LIST", "EPICS_CA_NAME_SERVERS"]


def test_an_epics_ca_trigger_hands_the_dispatcher_the_ca_search_variables(
    tmp_path: Path,
) -> None:
    """A triggers file with an ``epics_ca`` trigger is all the profile says.

    The dispatcher's container is handed named variables only, never the env
    chain, so its Channel Access source searched with the library defaults and
    never found a channel behind a gateway unless the profile repeated the
    names in ``dispatch.env``. The worker's block gains nothing: it lists the
    whole chain as its ``env_file``.
    """
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "ca_triggers.yml").write_text(_CA_TRIGGERS)
    _write_config(project_path)

    _inject_dispatch(
        _dispatch(triggers="ca_triggers.yml"),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    services = _read_config(project_path)["services"]
    assert list(services["event_dispatcher"]["env"]) == _CA_SEARCH
    assert "env" not in services["dispatch_worker"]


def test_a_declared_name_is_kept_first_and_never_repeated(tmp_path: Path) -> None:
    """``dispatch.env`` and the sources' variables are one list on the dispatcher."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "ca_triggers.yml").write_text(_CA_TRIGGERS)
    _write_config(project_path)

    declared = ["SITE_KNOB", "EPICS_CA_NAME_SERVERS"]
    _inject_dispatch(
        _dispatch(triggers="ca_triggers.yml", env=declared),
        profile_dir=profile_dir,
        project_path=project_path,
    )

    services = _read_config(project_path)["services"]
    assert list(services["event_dispatcher"]["env"]) == [
        "SITE_KNOB",
        "EPICS_CA_NAME_SERVERS",
        "EPICS_CA_ADDR_LIST",
        "EPICS_CA_AUTO_ADDR_LIST",
    ]
    assert list(services["dispatch_worker"]["env"]) == declared


def test_inject_dispatch_omits_the_env_axis_when_nothing_is_declared(tmp_path: Path) -> None:
    """An undeclared axis writes no key, so config.yml is what it always was."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    _write_config(project_path)

    _inject_dispatch(_dispatch(), profile_dir=profile_dir, project_path=project_path)

    services = _read_config(project_path)["services"]
    assert "env" not in services["event_dispatcher"]
    assert "env" not in services["dispatch_worker"]


def _inject_facility_name(
    tmp_path: Path,
    *,
    facility: dict | None = None,
    identity: dict | None = None,
    handed: str = "",
) -> str:
    """Inject a bundled dispatch block and return the dispatcher's facility name.

    ``identity`` is written as the project's facility file; ``handed`` is the
    name the build passes in memory.
    """
    project_path = tmp_path / "project"
    project_path.mkdir()
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    _write_config(project_path, facility=facility)
    if identity is not None:
        document = {"schema": FACILITY_HEADER, "identity": identity}
        (project_path / "facility.json").write_text(json.dumps(document), encoding="utf-8")

    _inject_dispatch(
        _dispatch(),
        profile_dir=profile_dir,
        project_path=project_path,
        facility_name=handed,
    )

    return _read_config(project_path)["services"]["event_dispatcher"]["facility_name"]


def test_inject_dispatch_shows_the_handed_facility_name_by_default(tmp_path: Path) -> None:
    """The dispatcher shows the name the build hands it."""
    name = _inject_facility_name(tmp_path, handed="Example Research Facility")

    assert name == "Example Research Facility"


def test_inject_dispatch_reads_the_facility_file_when_handed_no_name(tmp_path: Path) -> None:
    """With no handed name the dispatcher shows the project's facility identity."""
    name = _inject_facility_name(
        tmp_path, identity={"code": "erf", "name": "Example Research Facility"}
    )

    assert name == "Example Research Facility"


def test_inject_dispatch_ignores_the_configs_facility_block(tmp_path: Path) -> None:
    """The config's ``facility.name`` names nothing."""
    name = _inject_facility_name(tmp_path, facility={"name": "Configured Facility"})

    assert name == ""


def test_inject_dispatch_renders_an_empty_name_when_neither_is_set(tmp_path: Path) -> None:
    """Neither set renders an empty name."""
    assert _inject_facility_name(tmp_path) == ""
