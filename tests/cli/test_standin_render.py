"""What a whole ``osprey build`` renders for the live stand-in, and without it.

Every unit behind the stand-in has its own module — the derived overrides
(``test_standin_overrides.py``), the service injection
(``test_inject_va_gateways.py``), the compose instance loop
(``tests/deployment/test_va_compose_instances.py``), the recorder's machine
(``tests/deployment/test_recorder_compose_target.py``), the profile refusals
(``test_standin_validate.py``). What none of them can show is that the
pieces still agree once a real build has run end to end: the injector writes
``services.standin`` and the override writer points the
``connector.standin`` gateways at a port, and nothing but a full render
proves those two are the SAME port — and that the recorder's Channel Access
address is NOT that port, because the archive is the virtual accelerator's. A
deployment where any pair of those disagrees still builds; it just sends the
operator somewhere they were not told about.

The stand-in is a **third control target** here, not a rewrite of the first, and
that is the sharpest thing a whole-build test can pin. ``live`` is the machine
the facility authored under ``epics:``; the build adds a
``control_system.connector.standin`` block beside it and touches nothing
else in ``control_system``. So the module builds the exemplar for real, twice —
once with ``virtual_accelerator.standin`` set and once with the key removed
— and reads the finished artifacts back the way the things that consume them do:
parsed YAML for the values, raw text for the claims that are about comments and
ordering, and the ``containers`` health category for the row ``osprey health``
grows.

**The off-state build is the anchor.** The promise a stand-in makes to every
deployment that does not want one is that it costs them nothing, and the way to
state that is not a text grep over ``build/``: the config template documents the
profile key in its own prose, the staged ``.j2`` sources are copied into
``build/services/`` verbatim, and a checkout whose path happens to contain the
words matches too. All three are hits that mean nothing. What means something
is the parsed shape — no ``standin`` service, no ``standin``
container, no ``connector.standin`` block, the facility's own gateways — so
that is what is asserted, artifact by artifact.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from ruamel.yaml import YAML

import osprey.health.core.containers as containers_mod
from osprey.deployment.deployment_record import DeploymentRecord
from osprey.health.core.containers import containers
from osprey.health.models import CheckResult, Status
from osprey.mcp_server.control_system.connector_host_manager import target_display_metadata
from osprey.port_layout import default_port
from osprey_connectors.write_target import KIND_BANNERS
from tests.cli._lifecycle_build import invoke_build_in
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME, build_exemplar_repo

#: Every test here renders a deployment for real — seconds each, not
#: milliseconds — which is the property that makes them worth having.
pytestmark = pytest.mark.slow

#: The port the stand-in is reserved on throughout the codebase.
STANDIN_PORT = 5074

#: The stand-in's published label (C-WORDS). The simulator's banner also says
#: "nothing moves" (D4), so the rehearsal is told apart by its whole banner.
REHEARSAL_LABEL = KIND_BANNERS["rehearsal"]
NOTHING_MOVES = "nothing moves"

#: The exemplar's own virtual accelerator, and therefore the port the stand-in
#: must NOT land on.
VA_PORT = 5064

#: Where the preset's bluesky bridge lands. Looked up rather than spelled: the
#: two collision tests below need A PORT SOME OTHER SERVICE ALREADY HOLDS, and
#: which port that is belongs to the layout — ``tests/test_port_layout.py``
#: pins the number itself. The preset names none, so the bridge takes this slot.
BLUESKY_PORT = default_port("bluesky")

#: What the Demo template's VA block proves, and so what the
#: ``standin`` target must prove too.
VA_PROBE_CHANNEL = "SR:VAC:GAUGE:SR01:PRESSURE:RB"

#: The ``epics`` block the template ships — the ``live`` target's, which a
#: build must render untouched whether or not a stand-in was asked for. The
#: gateways and probe channel ship commented out (authoring them is the
#: go-live edit), so untouched means the timeout and nothing else.
SHIPPED_EPICS_BLOCK = {"timeout_s": 5.0}

#: The opening of the note ``osprey build`` used to write above an
#: acknowledgment it derived for the operator. Nothing derives one now — the
#: stand-in is not ``live``, so ``live`` has nothing to acknowledge that the
#: operator did not say themselves.
ACK_NOTE_OPENING = "# Written by `osprey build` for the live stand-in: the `epics` gateways"

#: The commented example the profile ships for the acknowledgment, and the two
#: commented gateway-port examples beside it. They are the instructions for
#: pointing a deployment at a real machine by hand, and no build consumes them.
#: Preset keys are flat and dotted, so the comment carries the whole path.
COMMENTED_ACK_EXAMPLE = "# control_system.target_switch.live_gateway_acknowledged:"
#: The prose that stands in for the gateway-port examples. No value ships:
#: a gateway port is derived from `services.virtual_accelerator.port`, and
#: the one case that needs a written one is documented instead of shown.
GATEWAY_PORT_PROSE = "reach a VA this deployment does not run"

#: The profile's own comment on the limits pair. It explains the KEYS
#: rather than the shipped values, so it stays true for a deployment that sets
#: either — nothing rewrites it at build time.
LIMITS_COMMENT = "Limits are optional."

#: Where a profile names the machine every session starts on, and the baseline a
#: deployment with no stand-in falls back to.
BASELINE_TYPE_KEY = "control_system.type"
VIRTUAL_ACCELERATOR = "virtual_accelerator"

_ruamel = YAML(typ="rt")


# ── Building the exemplar, with the key and without it ───────────────────────


def _set_standin(repo: Path, port: int | None) -> None:
    """Set or clear ``virtual_accelerator.standin`` in the repo's profile.

    Written through ruamel rather than by string surgery so this keeps working
    whichever way the shipped preset spells the block once it carries a
    stand-in by default — and so the *cleared* case stays a real off-state test
    rather than a no-op the day the preset starts shipping the key.
    """
    profile_path = repo / "profile.yml"
    profile = _ruamel.load(profile_path)
    block = profile["virtual_accelerator"]
    if port is None:
        block.pop("standin", None)
    else:
        block["standin"] = port
    _ruamel.dump(profile, profile_path)


def _set_config_entries(repo: Path, entries: dict[str, Any]) -> None:
    """Add dotted entries to the repo profile's own ``config:`` block."""
    profile_path = repo / "profile.yml"
    profile = _ruamel.load(profile_path)
    for key, value in entries.items():
        profile["config"][key] = value
    _ruamel.dump(profile, profile_path)


def _drop_profile_blocks(repo: Path, names: tuple[str, ...]) -> None:
    """Remove whole top-level blocks from the repo's profile."""
    profile_path = repo / "profile.yml"
    profile = _ruamel.load(profile_path)
    for name in names:
        profile.pop(name, None)
    _ruamel.dump(profile, profile_path)


def _drop_config_entries(repo: Path, keys: tuple[str, ...]) -> None:
    """Remove dotted entries the repo profile's own ``config:`` block spells."""
    profile_path = repo / "profile.yml"
    profile = _ruamel.load(profile_path)
    for key in keys:
        del profile["config"][key]
    _ruamel.dump(profile, profile_path)


def _build(repo: Path) -> Path:
    result = invoke_build_in(repo)
    assert result.exit_code == 0, (
        f"build failed (exit={result.exit_code})\n{result.output}\n{result.exception}"
    )
    return repo / "build"


def _exemplar(
    dest: Path,
    *,
    standin: int | None,
    config: dict[str, Any] | None = None,
    drop_blocks: tuple[str, ...] = (),
    drop_config: tuple[str, ...] = (),
) -> Path:
    """A seeded exemplar repo with the stand-in key set (or removed) as asked.

    The exemplar opens on the sandbox simulator
    (``control_system.type: virtual_accelerator``); removing the stand-in
    leaves that baseline in place, and the ``setdefault`` pins it explicitly so
    a caller naming ``control_system.type`` itself is left alone.
    """
    dest.mkdir(parents=True, exist_ok=True)
    repo = build_exemplar_repo(dest / EXEMPLAR_DIRNAME, seed_env=True)
    _set_standin(repo, standin)
    if drop_blocks:
        _drop_profile_blocks(repo, drop_blocks)
    if drop_config:
        _drop_config_entries(repo, drop_config)
    entries = dict(config or {})
    if standin is None:
        entries.setdefault(BASELINE_TYPE_KEY, VIRTUAL_ACCELERATOR)
    if entries:
        _set_config_entries(repo, entries)
    return repo


@pytest.fixture(scope="module")
def standin_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``build/`` of an exemplar deployment that stands a live stand-in up."""
    repo = _exemplar(tmp_path_factory.mktemp("standin"), standin=STANDIN_PORT)
    return _build(repo)


@pytest.fixture(scope="module")
def plain_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``build/`` of the same deployment with the stand-in key removed."""
    repo = _exemplar(tmp_path_factory.mktemp("plain"), standin=None)
    return _build(repo)


# ── Reading the artifacts back ───────────────────────────────────────────────


def _config(build: Path) -> dict[str, Any]:
    return yaml.safe_load((build / "config.yml").read_text(encoding="utf-8"))


def _config_text(build: Path) -> str:
    return (build / "config.yml").read_text(encoding="utf-8")


def _profile_text(build: Path) -> str:
    """The deployment's own ``profile.yml``, comments and all.

    Half of what this file pins is prose an operator reads beside the key it
    explains, and that prose lives where the operator edits. A rendered
    ``build/config.yml`` carries the values without it.
    """
    return (build.parent / "profile.yml").read_text(encoding="utf-8")


def _compose(build: Path, service: str) -> dict[str, Any]:
    path = build / "services" / service / "docker-compose.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _rendered_composes(build: Path) -> dict[str, dict[str, Any]]:
    """Every rendered service compose file, keyed by its service directory."""
    return {
        path.parent.name: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted((build / "services").glob("*/docker-compose.yml"))
    }


def _rendered_configs(build: Path) -> dict[str, dict[str, Any]]:
    """The deployment's own rendered config, plus one per render project."""
    configs = {"<deployment>": _config(build)}
    for path in sorted(build.glob(f"{EXEMPLAR_DIRNAME}-*/config.yml")):
        configs[path.parent.name] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return configs


# ── FR-10: what the rendered config says about the third target ──────────────


class TestTheRenderedConfigDescribesTheStandIn:
    """``build/config.yml`` after a build that asked for a stand-in."""

    def test_standin_render_declares_a_second_instance_of_one_service(self, standin_build) -> None:
        """One template directory, two service blocks, deployed in order.

        The shared ``path`` is the whole shape: the stand-in is a second
        INSTANCE of the virtual accelerator's compose template, not a second
        service, so nothing is staged under ``services/standin/`` and the
        two blocks differ only in the port they serve.
        """
        config = _config(standin_build)

        assert config["services"]["standin"] == {
            "path": "./services/virtual_accelerator",
            "port": STANDIN_PORT,
        }
        assert (
            config["services"]["standin"]["path"]
            == (config["services"]["virtual_accelerator"]["path"])
        )
        deployed = config["deployed_services"]
        assert deployed.count("standin") == 1
        assert deployed.index("standin") == deployed.index("virtual_accelerator") + 1
        assert not (standin_build / "services" / "standin").exists()

    def test_standin_render_dials_the_stand_in_from_both_gateway_lanes(self, standin_build) -> None:
        """Loopback, the profile's port, name-server transport, both roles.

        Both roles and not just ``read_only``: a write-enabled session moves to
        ``write_access``, and a stand-in that only the readonly lane reaches
        would send the write that matters to whatever the template shipped.
        """
        config = _config(standin_build)
        standin = config["control_system"]["connector"]["standin"]

        assert standin["gateways"] == {
            "read_only": {
                "address": "localhost",
                "port": STANDIN_PORT,
                "use_name_server": True,
            },
            "write_access": {
                "address": "localhost",
                "port": STANDIN_PORT,
                "use_name_server": True,
            },
        }
        # The same port the service block names — the agreement no unit test of
        # either writer can make on its own.
        assert standin["gateways"]["read_only"]["port"] == config["services"]["standin"]["port"]

    def test_standin_render_carries_the_probe_channel_across(self, standin_build) -> None:
        """A target with no probe channel is never switched to, so it carries one."""
        connectors = _config(standin_build)["control_system"]["connector"]

        assert connectors["standin"]["probe_channel"] == VA_PROBE_CHANNEL
        assert (
            connectors["standin"]["probe_channel"]
            == connectors["virtual_accelerator"]["probe_channel"]
        )

    def test_standin_render_leaves_the_sandbox_gateways_portless(self, standin_build) -> None:
        """The VA's own rows are default-filled from its service port, so no port."""
        connectors = _config(standin_build)["control_system"]["connector"]
        va_gateways = connectors["virtual_accelerator"]["gateways"]

        assert va_gateways
        for row in va_gateways.values():
            assert "port" not in row, va_gateways

    def test_standin_render_leaves_the_live_targets_own_block_alone(self, standin_build) -> None:
        """``live`` is the facility's machine on a stand-in deployment too.

        The reason the stand-in is a third target rather than a rewrite: the
        gateways under ``epics:`` read exactly as the facility authored them,
        and the build adds no probe channel there either. This is what lets a
        deployment already pointed at hardware rehearse beside it.
        """
        epics = _config(standin_build)["control_system"]["connector"]["epics"]

        assert epics == SHIPPED_EPICS_BLOCK
        assert "probe_channel" not in epics

    def test_standin_render_takes_its_limits_posture_from_the_profile(self, standin_build) -> None:
        """The limits mode is stated by the profile, not derived.

        The exemplar preset authors the limits pair itself, and that is where
        the rendered values come from —
        ``test_standin_render_builds_with_an_unstated_limits_posture`` makes
        the other half of the claim, that nothing puts back a pair the profile
        drops.

        What is pinned here is the rendered *line*: nothing rewrites the
        comment beside the key, so the shipped comment has to explain the key
        rather than the value the template happened to ship.
        """
        limits = _config(standin_build)["control_system"]["limits_checking"]

        assert limits["enabled"] is True
        assert limits["mode"] == "optional"

        # The explanation stays where the operator edits: beside the key in
        # profile.yml, not in the render the build overwrites.
        rows = _profile_text(standin_build).splitlines()
        key = next(
            i
            for i, row in enumerate(rows)
            if row.strip().startswith("control_system.limits_checking.mode:")
        )
        assert "mode: optional" in rows[key]
        prose = "\n".join(row for row in reversed(rows[:key]) if row.strip().startswith("#"))
        assert LIMITS_COMMENT in prose, "the comment explaining the key no longer sits above it"

    def test_standin_render_publishes_the_stand_in_as_the_rehearsal(self, standin_build) -> None:
        """Every rendered config names its own stand-in the rehearsal (C-WORDS).

        The label is what the roster, the identity line and a tool error read,
        so a whole build is where the words are pinned against the endpoint
        the build itself pointed the ``standin`` slot at. The facility's own
        machine never says "nothing moves", and the simulator carries its own
        banner, never the rehearsal's.
        """
        for name, config in _rendered_configs(standin_build).items():
            metadata = target_display_metadata(config)
            assert metadata["standin"]["label"] == REHEARSAL_LABEL, name
            assert metadata["standin"]["target_kind"] == "rehearsal", name
            assert "LIVE MACHINE" not in metadata["standin"]["label"], name
            assert NOTHING_MOVES not in metadata["live"]["label"].lower(), name
            assert metadata["va"]["label"] != REHEARSAL_LABEL, name
            assert metadata["va"]["target_kind"] == "virtual", name

    def test_standin_render_derives_no_operator_acknowledgment(self, standin_build) -> None:
        """``live`` has nothing to acknowledge that the operator did not say.

        The acknowledgment is a claim about the real machine, and while the
        build pointed ``live`` at the stand-in it had to make that claim on the
        operator's behalf. ``live`` is the facility's own block again, so the
        key goes back to being the operator's — the commented example the
        template ships stays standing, and no value is written above it.
        """
        config = _config(standin_build)
        text = _config_text(standin_build)
        profile = _profile_text(standin_build)

        target_switch = config["control_system"].get("target_switch") or {}
        assert "live_gateway_acknowledged" not in target_switch
        assert "    live_gateway_acknowledged:" not in text
        assert COMMENTED_ACK_EXAMPLE in profile
        assert ACK_NOTE_OPENING not in text


# ── SC-2: what a stand-in costs an epics deployment ──────────────────────────


@pytest.fixture(scope="module")
def epics_builds(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """``build/`` of one ``type: epics`` deployment, with a stand-in and without.

    ``va_archiver:`` comes off both profiles because the exemplar ships one and
    the archiver pairing refuses a simulated store on an ``epics`` baseline.
    So is ``apps:``: an application on the bridge is refused where no name
    server can be derived for the machine, and a facility names its own address
    for it. Neither profile states a limits posture. All three are alike on
    BOTH sides, which keeps the two profiles identical apart from the one key.
    """
    builds = []
    for side, standin in (("with", STANDIN_PORT), ("without", None)):
        repo = _exemplar(
            tmp_path_factory.mktemp(f"epics-{side}"),
            standin=standin,
            config={BASELINE_TYPE_KEY: "epics"},
            drop_blocks=("va_archiver", "apps"),
            drop_config=(
                "control_system.limits_checking.enabled",
                "control_system.limits_checking.mode",
            ),
        )
        builds.append(_build(repo))
    return builds[0], builds[1]


def test_standin_render_builds_with_an_unstated_limits_posture(
    epics_builds: tuple[Path, Path],
) -> None:
    """Take the pair out of the profile and nothing puts it back — nor is it required.

    Limits checking is opt-in per target, and the connector's per-write
    check is the enforcement point: a target whose posture is unstated
    builds no validator and opens no channel-limits database. So the stand-
    in's armed target builds fine with the pair absent — how strictly a
    deployment runs is a fact about the deployment, and a build neither
    invents it nor demands it.
    """
    with_standin, _without = epics_builds

    control_system = _config(with_standin)["control_system"]
    assert "standin" in control_system["connector"]
    assert "limits_checking" not in control_system, (
        "an unstated posture must not be filled in by the build"
    )


def test_standin_render_adds_only_the_standin_block_to_an_epics_deployment(
    epics_builds: tuple[Path, Path],
) -> None:
    """A facility pointed at its own machine can stand a rehearsal up beside it.

    The whole feature in one assertion, and the one no unit can make: build the
    same ``type: epics`` deployment twice, once with the stand-in key and once
    without, and the two rendered configs differ by the stand-in's own three
    additions — its connector block, its service registration, and its
    ``deployed_services`` entry — and by nothing else.

    Stated in both directions on purpose. The parsed comparison says no VALUE
    moved; the text diff says no LINE was taken away, which is the half that
    catches a build consuming a comment the facility was meant to keep reading.
    """
    with_standin, without = epics_builds
    standin_repo, plain_repo = with_standin.parent, without.parent

    rendered = _config(with_standin)
    baseline = _config(without)

    # Two repos means two checkout paths, and the render states its own. That
    # is the fixture's difference, not the stand-in's, so it comes out of both
    # sides here and out of the text below.
    assert rendered.pop("project_root") == str(standin_repo)
    assert baseline.pop("project_root") == str(plain_repo)

    standin_block = rendered["control_system"]["connector"].pop("standin")
    assert set(standin_block) == {"gateways", "probe_channel"}
    assert standin_block["gateways"]["read_only"]["port"] == STANDIN_PORT
    assert rendered["services"].pop("standin")["port"] == STANDIN_PORT
    rendered["deployed_services"].remove("standin")

    assert rendered == baseline

    removed = [
        line
        for line in difflib.unified_diff(
            _config_text(without).replace(str(plain_repo), "<repo>").splitlines(),
            _config_text(with_standin).replace(str(standin_repo), "<repo>").splitlines(),
            lineterm="",
            n=0,
        )
        if line.startswith("-") and not line.startswith("---")
    ]
    assert removed == [], "the build took lines away from the facility's own render"


# ── The compose files the operator ends up with ──────────────────────────────


class TestTheRenderedComposeStandsTwoMachinesUp:
    """``build/services/*/docker-compose.yml`` after the same build."""

    def test_standin_render_describes_a_second_container(self, standin_build) -> None:
        """Two soft-IOCs out of one template, each named for what it serves."""
        compose = _compose(standin_build, "virtual_accelerator")

        assert list(compose["services"]) == ["virtual-accelerator", "standin"]
        standin = compose["services"]["standin"]
        assert standin["ports"] == [f"127.0.0.1:{STANDIN_PORT}:{STANDIN_PORT}/tcp"]
        assert standin["environment"]["EPICS_CA_SERVER_PORT"] == str(STANDIN_PORT)
        assert compose["services"]["virtual-accelerator"]["environment"][
            "EPICS_CA_SERVER_PORT"
        ] == str(VA_PORT)
        # One image, built once: the two instances can never disagree about
        # their Channel Access stack.
        assert standin["image"] == compose["services"]["virtual-accelerator"]["image"]

    def test_standin_render_records_the_sandbox_not_the_stand_in(self, standin_build) -> None:
        """The archive belongs to the machine it records, and that is the simulator.

        The stand-in rehearses the facility's real machine and is shown that
        machine's past; the deployment's own store is the virtual accelerator's.
        Both wiring sites are read back separately because they have to name
        the same instance: a recorder that waits on one machine and reads from
        another is a deploy-time race that looks like an empty archive.
        """
        recorder = _compose(standin_build, "archiver_recorder")["services"]["archiver-recorder"]

        assert recorder["environment"]["EPICS_CA_NAME_SERVERS"] == f"virtual-accelerator:{VA_PORT}"
        assert recorder["depends_on"]["virtual-accelerator"] == {"condition": "service_healthy"}
        assert "standin" not in recorder["depends_on"]


# ── FR-7: the row ``osprey health`` grows ────────────────────────────────────


class _FakeProc:
    """Minimal subprocess stand-in for the runtime's ``--version`` call."""

    def __init__(self, stdout: bytes) -> None:
        self._stdout = stdout
        self.returncode: int | None = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""


async def _probe(spec, _ctx):  # test double
    return CheckResult(spec["name"], spec["category"], Status.OK, f"{spec['container']}: running")


async def test_standin_render_grows_a_container_health_row(
    standin_build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``osprey health`` watches the stand-in because the build deployed it.

    The category derives one ``container_<service>`` row per entry in
    ``deployed_services``, so this is really an assertion about the config the
    build wrote: a stand-in that never joined that list would run unwatched,
    and the deployment's own health report would say nothing about a machine it
    stands up. Fed the REAL rendered config rather than a hand-built one, since
    the list is exactly what the build is being asked about.
    """
    monkeypatch.setattr(
        containers_mod,
        "read_deployment_record",
        lambda _root: DeploymentRecord("docker", "standin"),
    )

    async def _fake_exec(*_a: object, **_k: object) -> _FakeProc:
        return _FakeProc(b"Docker version 27.0.0")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    rows = await containers(_config(standin_build), probe=_probe)()

    names = [row.name for row in rows]
    assert "container_standin" in names
    assert names.count("container_standin") == 1
    assert names.index("container_standin") == names.index("container_virtual_accelerator") + 1


# ── FR-1: a build that did not ask for one ───────────────────────────────────


class TestABuildWithoutTheKeyIsUntouched:
    """The stand-in costs a deployment that does not want one nothing."""

    def test_standin_render_off_leaves_no_stand_in_in_any_rendered_config(
        self, plain_build
    ) -> None:
        """Not the deployment's config, and not any render's either.

        Every rendered config is checked rather than only the deployment's,
        because the stand-in's port is projected into attached renders ungated
        — which is right when there IS one, and would be a phantom machine in
        a render's roster when there is not.
        """
        for name, config in _rendered_configs(plain_build).items():
            assert "standin" not in config.get("services", {}), name
            assert "standin" not in (config.get("deployed_services") or []), name
            connector = config["control_system"].get("connector") or {}
            assert "standin" not in connector, name

    def test_standin_render_off_never_publishes_a_rehearsal(self, plain_build) -> None:
        """No stand-in built: no slot, in any rendered config, is a rehearsal.

        A ``standin`` target that is not this deployment's stand-in reads as
        the real machine — the label and the kind both — as it did before the
        rehearsal had a name. Only the simulator says "nothing moves", under
        its own banner.
        """
        for name, config in _rendered_configs(plain_build).items():
            metadata = target_display_metadata(config)
            for target, meta in metadata.items():
                assert meta["label"] != REHEARSAL_LABEL, f"{name}/{target}"
                assert meta["target_kind"] != "rehearsal", f"{name}/{target}"
                if meta["target_kind"] != "virtual":
                    assert NOTHING_MOVES not in meta["label"].lower(), f"{name}/{target}"
            assert metadata["standin"]["target_kind"] == "real", name

    def test_standin_render_off_leaves_no_stand_in_container(self, plain_build) -> None:
        """No second instance, and nothing waiting on or reading from one."""
        for service, compose in _rendered_composes(plain_build).items():
            for name, block in (compose.get("services") or {}).items():
                assert name != "standin", service
                assert "standin" not in (block.get("depends_on") or {}), f"{service}/{name}"
                environment = block.get("environment") or {}
                if isinstance(environment, dict):
                    assert "VA_STANDIN_BPM_ERRORS" not in " ".join(
                        str(value) for value in environment.values()
                    ), f"{service}/{name}"

        va = _compose(plain_build, "virtual_accelerator")
        assert list(va["services"]) == ["virtual-accelerator"]
        recorder = _compose(plain_build, "archiver_recorder")["services"]["archiver-recorder"]
        assert recorder["environment"]["EPICS_CA_NAME_SERVERS"] == f"virtual-accelerator:{VA_PORT}"

    def test_standin_render_off_keeps_the_facilitys_own_epics_block(self, plain_build) -> None:
        """The shipped block, untouched — no gateways invented, no probe channel copied in."""
        control_system = _config(plain_build)["control_system"]

        assert control_system["type"] == VIRTUAL_ACCELERATOR
        assert control_system["connector"]["epics"] == SHIPPED_EPICS_BLOCK
        assert "probe_channel" not in control_system["connector"]["epics"]
        # The profile's own limits pair, unchanged by the stand-in going away:
        # the limits posture was never the stand-in's to decide either way.
        assert control_system["limits_checking"]["mode"] == "optional"

    def test_standin_render_off_keeps_the_templates_own_examples(self, plain_build) -> None:
        """The commented examples are the instructions for going to the machine.

        A build that derives nothing must leave them standing — the
        acknowledgment example, the prose about when a gateway port is written
        by hand, and the comment on the limits pair, which explains the
        keys rather than the values and so is true either way. They live in
        profile.yml, where the operator edits; the render carries the values.
        """
        text = _config_text(plain_build)
        profile = _profile_text(plain_build)

        assert COMMENTED_ACK_EXAMPLE in profile
        assert "    live_gateway_acknowledged:" not in text
        assert GATEWAY_PORT_PROSE in profile
        assert LIMITS_COMMENT in profile

    def test_standin_render_off_is_stable_across_a_rebuild(
        self, plain_build: Path, tmp_path: Path
    ) -> None:
        """Rebuilding the same repo rewrites the same bytes.

        Scoped to the artifacts the stand-in would have changed — the rendered
        configs and the two compose files it touches — rather than the whole
        tree, because two other things there move for reasons of their own and
        pinning them here would pin someone else's invariant:
        ``.osprey-manifest.json`` carries a wall-clock timestamp, and the
        bluesky-web sidecar's roster secrets are resolved from the renders'
        rendered configs, which a FIRST build has not written yet.
        """
        # A copy, because the fixture's own tree is never written to. The one
        # thing it may change is the path the repo is at.
        repo = tmp_path / plain_build.parent.name
        shutil.copytree(plain_build.parent, repo, symlinks=True)

        def snapshot(build: Path) -> dict[str, str]:
            files = {
                f"config:{name}": path
                for name, path in {"<deployment>": build / "config.yml"}.items()
            }
            for path in sorted(build.glob(f"{EXEMPLAR_DIRNAME}-*/config.yml")):
                files[f"config:{path.parent.name}"] = path
            for service in ("virtual_accelerator", "archiver_recorder"):
                files[f"compose:{service}"] = build / "services" / service / "docker-compose.yml"
            return {
                key: path.read_text(encoding="utf-8").replace(str(build.parent), "<repo>")
                for key, path in files.items()
            }

        assert snapshot(_build(repo)) == snapshot(plain_build)


# ── The refusals, reached through a real build ───────────────────────────────


class TestTheBuildRefusesAnIncoherentStandIn:
    """Faults that only a profile can state, refused where an operator sees them."""

    def _refuse(self, repo: Path, caplog: pytest.LogCaptureFixture) -> str:
        with caplog.at_level(logging.ERROR):
            result = invoke_build_in(repo)
        assert result.exit_code != 0, result.output
        return caplog.text

    def test_standin_render_refuses_a_derived_key_spelled_in_the_profile(
        self, tmp_path: Path, caplog
    ) -> None:
        """One fact, two homes, free to disagree — named with the way out.

        Pinned on a stand-in gateway leaf, which is now the only kind of key the
        build reserves: the refusal sends an author who wants to address a
        machine to the ``epics`` block, because that block is theirs and the
        stand-in's is not.
        """
        repo = _exemplar(
            tmp_path,
            standin=STANDIN_PORT,
            config={"control_system.connector.standin.gateways.read_only.port": 5064},
        )

        text = self._refuse(repo, caplog)

        assert "The stand-in owns that key" in text
        assert "control_system.connector.standin.gateways.read_only.port" in text
        assert "control_system.connector.epics" in text
        # Refused before anything is published, so the previous build stands.
        assert not (repo / "build" / "config.yml").exists()

    def test_standin_render_refuses_a_port_another_service_claims(
        self, tmp_path: Path, caplog
    ) -> None:
        """The clash is named by the dotted key its author would edit.

        ``bluesky.port`` is a port the exemplar really claims, so this is the
        collision an operator actually meets rather than a staged one.
        """
        repo = _exemplar(tmp_path, standin=BLUESKY_PORT)

        text = self._refuse(repo, caplog)

        assert (
            f"virtual_accelerator.standin ({BLUESKY_PORT}) collides with "
            f"bluesky.port ({BLUESKY_PORT})" in text
        )
        assert not (repo / "build" / "config.yml").exists()
