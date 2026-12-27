"""Staged-artifact injection into the compose render paths.

Two artifacts are staged by the render and gated the same way — the
``channels.json`` the bluesky_web sidecar serves, behind
``channel_snapshot``, and the
queueserver worker's ``bluesky_devices.yml`` behind ``bluesky_devices``. Each
is one decision reaching three consumers: a render-context boolean, a file in
the service's build context, and the compose fragment's conditional mount —
and for the snapshot that decision reads the facility file at the root of the
render, whatever channel-finder mode the project configures.

Both are pinned across BOTH render paths — the full :func:`setup_build_dir` and
the incremental :func:`_incremental_setup_build_dir` — because a project's
first build takes one and every rebuild takes the other, and a divergence
between them is a deployment whose mounted file depends on which command last
ran. Same context value, same artifact bytes, same absence, and the same
removal of a stale file the decision has revoked.
"""

from __future__ import annotations

import json
import shutil
from importlib import resources
from pathlib import Path

import pytest
import yaml

from tests._facility_file import channel_tree, write_facility_file

BLUESKY_WEB_TEMPLATE = "services/bluesky_web/docker-compose.yml.j2"
OUT_DIR = Path("build") / "services" / "bluesky_web"
SNAPSHOT = OUT_DIR / "channels.json"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A minimal deployment repo holding the packaged bluesky_web service.

    The render helpers resolve every path against the working directory by
    contract (the build runs them from the repo root), so the fixture chdirs in.
    """
    import osprey
    from osprey.cli.build_injectors import _copy_shared_service_partials

    repo = tmp_path / "repo"
    packaged = resources.files(osprey).joinpath("templates", "services")
    for service in ("bluesky_web", "bluesky"):
        shutil.copytree(str(packaged / service), repo / "services" / service)
    # The shared macro partials travel with the template that imports them,
    # copied by the build's own helper — naming one here would leave the next
    # partial to fail as a TemplateNotFound.
    _copy_shared_service_partials(repo / "services")
    monkeypatch.chdir(repo)
    return repo


@pytest.fixture
def rendered_contexts(monkeypatch):
    """Record the context dict each render_template call receives.

    Observing the context directly pins the injection itself, independent of
    what the template does with it; the mount tests below parse the rendered
    YAML instead.
    """
    from osprey.deployment import compose_generator

    contexts: list[dict] = []
    real = compose_generator.render_template

    def recording(template_path, config, out_dir):
        contexts.append(config)
        return real(template_path, config, out_dir)

    monkeypatch.setattr(compose_generator, "render_template", recording)
    return contexts


def _facility_file(render: Path) -> Path:
    """Write a small facility file at the root of ``render``.

    Two channels, deliberately out of order, so a sorted snapshot is visible
    as a reordering rather than as a copy of the tree's own sequence.
    """
    return write_facility_file(render, channel_tree(readbacks=["SR:BPM:02:X", "SR:BPM:01:X"]))


def _config(repo: Path, facility_file: Path | None = None) -> dict:
    """The slice of project config the render paths and the decision read.

    ``facility_file`` is the file :func:`_facility_file` wrote for a project
    that runs a channel finder; ``None`` is a project with neither.
    """
    config: dict = {
        "project_name": "demo",
        "project_root": str(repo),
        # What prepare_compose_files records before either render helper runs:
        # the render root, which is where the facility file sits.
        "config_dir": str(repo),
        "build_dir": "./build",
        "services": {"bluesky_web": {}, "bluesky": {}},
        "deployment": {},
        "system": {"timezone": "UTC"},
        "deployed_services": [],
    }
    if facility_file is not None:
        config["channel_finder"] = {"pipeline_mode": "in_context"}
    return config


def _graph_config(repo: Path) -> dict:
    """The config slice a graph-paradigm project renders with.

    The only thing that makes the facility file findable is the ``config_dir``
    anchor, so a resolution that quietly fell back to something else would
    show up here as a missing snapshot.
    """
    config = _config(repo)
    config["channel_finder"] = {"pipeline_mode": "graph"}
    return config


def _run_full(config: dict) -> None:
    from osprey.deployment.compose_generator import setup_build_dir

    setup_build_dir(BLUESKY_WEB_TEMPLATE, config, {})


def _run_incremental(config: dict) -> None:
    from osprey.deployment.compose_generator import _incremental_setup_build_dir

    _incremental_setup_build_dir(BLUESKY_WEB_TEMPLATE, config, {}, str(OUT_DIR))


def test_paths_agree_when_the_facility_file_emits(repo, rendered_contexts):
    """Full and incremental renders inject the same flag and identical bytes."""
    config = _config(repo, _facility_file(repo))

    _run_full(config)
    assert rendered_contexts[0]["channel_snapshot"] is True
    full_bytes = SNAPSHOT.read_bytes()

    shutil.rmtree("build")
    _run_incremental(config)
    assert rendered_contexts[1]["channel_snapshot"] is True
    assert SNAPSHOT.read_bytes() == full_bytes

    # The artifact is what the sidecar's /channels route serves: the sorted
    # addresses, not the human-facing channel names.
    assert json.loads(full_bytes) == ["SR:BPM:01:X", "SR:BPM:02:X"]


def test_paths_agree_when_a_graph_mode_project_emits(repo, rendered_contexts):
    """A graph-mode project gets the same snapshot from either renderer.

    The channel-finder mode changes neither what the build writes nor which
    render path wrote it.
    """
    config = _graph_config(repo)
    _facility_file(repo)

    _run_full(config)
    assert rendered_contexts[0]["channel_snapshot"] is True
    full_bytes = SNAPSHOT.read_bytes()

    shutil.rmtree("build")
    _run_incremental(config)
    assert rendered_contexts[1]["channel_snapshot"] is True
    assert SNAPSHOT.read_bytes() == full_bytes

    # The channel addresses, sorted — not the tree's own ordering.
    assert json.loads(full_bytes) == ["SR:BPM:01:X", "SR:BPM:02:X"]


def test_paths_agree_when_no_facility_file_is_built(repo, rendered_contexts):
    """Without a facility file, both paths render no snapshot."""
    config = _config(repo)

    _run_full(config)
    assert rendered_contexts[0]["channel_snapshot"] is False
    assert not SNAPSHOT.exists()

    shutil.rmtree("build")
    _run_incremental(config)
    assert rendered_contexts[1]["channel_snapshot"] is False
    assert not SNAPSHOT.exists()


def test_incremental_rebuild_drops_a_stale_snapshot(repo, rendered_contexts):
    """A reused build directory cannot keep a snapshot the decision revoked."""
    OUT_DIR.mkdir(parents=True)
    SNAPSHOT.write_text('["SR:OLD:CHANNEL"]')

    _run_incremental(_config(repo))

    assert rendered_contexts[0]["channel_snapshot"] is False
    assert not SNAPSHOT.exists()


def test_other_services_never_compute_the_snapshot(repo, rendered_contexts, monkeypatch):
    """Only the services that serve the snapshot pay for the roster read."""
    from osprey.deployment import compose_generator

    def unexpected(_config):
        raise AssertionError("compute_channel_snapshot ran for a service serving no snapshot")

    monkeypatch.setattr(compose_generator, "compute_channel_snapshot", unexpected)

    other = repo / "services" / "other"
    other.mkdir()
    (other / "docker-compose.yml.j2").write_text("services: {}\n")

    from osprey.deployment.compose_generator import setup_build_dir

    setup_build_dir("services/other/docker-compose.yml.j2", _config(repo, _facility_file(repo)), {})

    assert rendered_contexts[0]["channel_snapshot"] is False
    assert not (Path("build") / "services" / "other" / "channels.json").exists()


RENDERED_COMPOSE = OUT_DIR / "docker-compose.yml"
CONFIG_MOUNT = "./build/services/bluesky_web/config.yml:/app/project/config.yml:ro"
SNAPSHOT_MOUNT = "./build/services/bluesky_web/channels.json:/app/project/channels.json:ro"


def _rendered_volumes() -> list[str]:
    """The bluesky-web service's volumes list in the rendered compose file."""
    document = yaml.safe_load(RENDERED_COMPOSE.read_text())
    return document["services"]["bluesky-web"]["volumes"]


def test_mount_present_when_the_snapshot_emits(repo):
    """An emitted snapshot gets its read-only bind mount beside config.yml."""
    _run_full(_config(repo, _facility_file(repo)))

    volumes = _rendered_volumes()
    assert SNAPSHOT_MOUNT in volumes
    assert CONFIG_MOUNT in volumes


@pytest.mark.parametrize(
    ("web_block", "with_facility_file"),
    [
        pytest.param({"channel_suggestions": {"enabled": False}}, True, id="disabled"),
        pytest.param({"channel_suggestions": {"max_channels": 1}}, True, id="over-guard"),
        pytest.param(None, False, id="no-facility-file"),
    ],
)
def test_mount_absent_when_the_decision_is_false(repo, web_block, with_facility_file):
    """Every non-emitting branch renders valid YAML without the snapshot mount."""
    config = _config(repo, _facility_file(repo) if with_facility_file else None)
    if web_block is not None:
        config["web"] = web_block

    _run_full(config)

    volumes = _rendered_volumes()
    assert not any("channels.json" in volume for volume in volumes)
    assert CONFIG_MOUNT in volumes


@pytest.mark.parametrize("with_facility_file", [True, False])
def test_the_optimizer_panel_mounts_its_own_snapshot_when_it_emits(repo, with_facility_file):
    """The optimizer_web sidecar serves the same list, from its own build directory."""
    import osprey
    from osprey.deployment.compose_generator import setup_build_dir

    packaged = resources.files(osprey).joinpath("templates", "services", "optimizer_web")
    shutil.copytree(str(packaged), repo / "services" / "optimizer_web")
    config = _config(repo, _facility_file(repo) if with_facility_file else None)
    config["services"] |= {"optimizer_web": {}, "optimizer": {}}

    setup_build_dir("services/optimizer_web/docker-compose.yml.j2", config, {})

    out_dir = Path("build") / "services" / "optimizer_web"
    document = yaml.safe_load((out_dir / "docker-compose.yml").read_text())
    mounts = [
        volume
        for volume in document["services"]["optimizer-web"]["volumes"]
        if "channels.json" in volume
    ]
    source = "./build/services/optimizer_web/channels.json"
    assert mounts == ([f"{source}:/app/project/channels.json:ro"] if with_facility_file else [])
    assert (out_dir / "channels.json").exists() is with_facility_file


def test_mount_present_when_the_graph_snapshot_emits(repo):
    """A graph-mode project's snapshot is mounted like any other."""
    config = _graph_config(repo)
    _facility_file(repo)

    _run_full(config)

    volumes = _rendered_volumes()
    assert SNAPSHOT_MOUNT in volumes
    assert CONFIG_MOUNT in volumes


@pytest.mark.parametrize(
    ("web_block", "with_facility_file"),
    [
        pytest.param({"channel_suggestions": {"enabled": False}}, True, id="graph-disabled"),
        pytest.param({"channel_suggestions": {"max_channels": 1}}, True, id="graph-over-guard"),
        pytest.param(None, False, id="graph-no-facility-file"),
    ],
)
def test_graph_mount_absent_when_the_decision_is_false(repo, web_block, with_facility_file):
    """Graph mode degrades the panel the same way the file paradigms do.

    A facility file sitting right there is not enough on its own: the switch
    and the size guard each end in a build that renders and a sidecar with
    nothing to suggest, as does a render no facility file was written into.
    """
    config = _graph_config(repo)
    if with_facility_file:
        _facility_file(repo)
    if web_block is not None:
        config["web"] = web_block

    _run_full(config)

    volumes = _rendered_volumes()
    assert not any("channels.json" in volume for volume in volumes)
    assert CONFIG_MOUNT in volumes


def test_a_rebuild_drops_a_stale_graph_snapshot(repo, rendered_contexts):
    """A facility file that is no longer there takes its mount with it.

    Fail-soft is by design, but it must be fail-soft all the way through: the
    rebuild has to drop the file the previous build wrote AND the mount that
    named it, or the deployment comes up binding a path nothing produces.
    """
    config = _graph_config(repo)
    _facility_file(repo)
    _run_full(config)
    assert SNAPSHOT.exists()

    _facility_file(repo).unlink()
    _run_incremental(_graph_config(repo))

    assert rendered_contexts[-1]["channel_snapshot"] is False
    assert not SNAPSHOT.exists()
    assert not any("channels.json" in volume for volume in _rendered_volumes())


def test_the_facility_file_resolves_through_config_dir(repo, tmp_path, rendered_contexts):
    """``config_dir`` is the anchor for the facility file, not the cwd.

    The test pulls the two directories apart: a facility file reachable only
    from ``config_dir`` must be found, and one reachable only from the working
    directory must not be.
    """
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    config = _graph_config(repo)
    config["config_dir"] = str(render_dir)
    _facility_file(render_dir)
    assert not (repo / "facility.json").exists()

    _run_full(config)
    assert rendered_contexts[0]["channel_snapshot"] is True
    assert json.loads(SNAPSHOT.read_bytes()) == ["SR:BPM:01:X", "SR:BPM:02:X"]

    # And the inverse: the facility file in the working directory, the anchor
    # pointing somewhere without one. Nothing is found, and the build still
    # renders.
    shutil.rmtree("build")
    _facility_file(repo)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    config["config_dir"] = str(elsewhere)
    # Deliberately no facility file under the new anchor: the one in the
    # working directory is not what the roster reads, and must not be found.

    _run_full(config)
    assert rendered_contexts[1]["channel_snapshot"] is False
    assert not SNAPSHOT.exists()
    assert not any("channels.json" in volume for volume in _rendered_volumes())


# ---------------------------------------------------------------------------
# The queueserver worker's device file: the same paired shape, one artifact
# over.
#
# `_stage_bluesky_devices` answers a richer question than the snapshot's
# (authored / derived / in process / nothing), but the property that has to hold
# across the two renderers is identical: one decision, one boolean in the
# context, one set of bytes in the build context, and nothing left behind when
# the decision goes the other way.
# ---------------------------------------------------------------------------

BLUESKY_TEMPLATE = "services/bluesky/docker-compose.yml.j2"
DEVICES_OUT_DIR = Path("build") / "services" / "bluesky"
DEVICES = DEVICES_OUT_DIR / "bluesky_devices.yml"
DEVICES_RELPATH = "data/bluesky_devices.yml"
DEVICES_MOUNT = (
    "./build/services/bluesky/bluesky_devices.yml:/app/project/data/bluesky_devices.yml:ro"
)

#: A document the worker's own loader accepts in full. A file with problems is
#: a refusal rather than a staging decision (the worker skips malformed entries
#: with a warning, so a bad file would deploy healthy and silently short a
#: device), and that refusal is not what this module is pinning.
DEVICES_DOCUMENT = """\
settables:
  - name: COR:H:01
    setpoint: COR:H:01:SP
    readback: COR:H:01:RB
readables:
  - name: BPM:01:X
    pv: BPM:01:X
"""


def _devices_config(repo: Path, *, authored: bool, in_process: bool = False) -> dict:
    """The config slice the device staging reads.

    The connector's wire is read first, because the simulator in process serves
    no Channel Access and is browse-only whatever file is lying around.
    """
    config = _config(repo)
    config["control_system"] = (
        {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
            "writes_enabled": False,
        }
        if in_process
        else {"type": "epics", "writes_enabled": False}
    )
    if authored:
        document = repo / DEVICES_RELPATH
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(DEVICES_DOCUMENT, encoding="utf-8")
    return config


def _run_full_bluesky(config: dict) -> None:
    from osprey.deployment.compose_generator import setup_build_dir

    setup_build_dir(BLUESKY_TEMPLATE, config, {})


def _staged_device_mounts() -> list[str]:
    """The device binds the rendered bluesky compose file declares, if any."""
    document = yaml.safe_load((DEVICES_OUT_DIR / "docker-compose.yml").read_text())
    return [
        volume
        for service in document["services"].values()
        for volume in service.get("volumes") or []
        if "bluesky_devices" in str(volume)
    ]


def _run_incremental_bluesky(config: dict) -> None:
    from osprey.deployment.compose_generator import _incremental_setup_build_dir

    _incremental_setup_build_dir(BLUESKY_TEMPLATE, config, {}, str(DEVICES_OUT_DIR))


def test_device_paths_agree_when_a_file_is_authored(repo, rendered_contexts):
    """Full and incremental renders stage the same flag and identical bytes.

    Byte equality is the load-bearing half: a two-lane deploy renders this one
    directory twice and a running deployment holds the staged file as a bind
    mount, so a rebuild that produced different bytes would swap a live
    worker's device set underneath it.
    """
    config = _devices_config(repo, authored=True)

    _run_full_bluesky(config)
    assert rendered_contexts[0]["bluesky_devices"] is True
    full_bytes = DEVICES.read_bytes()

    shutil.rmtree("build")
    _run_incremental_bluesky(config)
    assert rendered_contexts[1]["bluesky_devices"] is True
    assert DEVICES.read_bytes() == full_bytes

    # The staged file is a copy of what the operator authored, under the
    # basename the staging step owns — the authored filename never travels.
    assert full_bytes == DEVICES_DOCUMENT.encode("utf-8")

    # And the third consumer of the same decision: the mount that puts the
    # staged file where the worker's env var says to look for it.
    assert _staged_device_mounts() == [DEVICES_MOUNT]


def test_device_paths_agree_when_no_file_is_configured(repo, rendered_contexts):
    """With nothing to stage, both paths render a browse-only worker.

    Fail-closed: no file staged means no mount and no env var, so the worker
    comes up able to browse plans and run none — rather than naming a file the
    mount does not carry, which fails its own load instead.
    """
    config = _devices_config(repo, authored=False)

    _run_full_bluesky(config)
    assert rendered_contexts[0]["bluesky_devices"] is False
    assert not DEVICES.exists()

    shutil.rmtree("build")
    _run_incremental_bluesky(config)
    assert rendered_contexts[1]["bluesky_devices"] is False
    assert not DEVICES.exists()
    assert _staged_device_mounts() == []


def test_an_in_process_deployment_stages_no_devices_on_either_path(repo, rendered_contexts):
    """The simulator in process serves no Channel Access, authored file or not.

    Decided before the file is even looked at, so an authored document cannot
    make an in-process deployment look like it can steer anything.
    """
    config = _devices_config(repo, authored=True, in_process=True)

    _run_full_bluesky(config)
    assert rendered_contexts[0]["bluesky_devices"] is False
    assert not DEVICES.exists()

    shutil.rmtree("build")
    _run_incremental_bluesky(config)
    assert rendered_contexts[1]["bluesky_devices"] is False
    assert not DEVICES.exists()


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_run_full_bluesky, id="full"),
        pytest.param(_run_incremental_bluesky, id="incremental"),
    ],
)
def test_a_rebuild_drops_a_stale_device_file(repo, rendered_contexts, run):
    """Neither renderer may leave a device set the deployment no longer has.

    The incremental path reuses the directory, and the full path can be handed
    one a previous build wrote — so a deployment that stops having devices (the
    authored file deleted, the simulator moved in process) must stop
    mounting the previous render's, on either path.
    """
    DEVICES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEVICES.write_text("settables: [{name: STALE, setpoint: STALE:SP}]\n", encoding="utf-8")

    run(_devices_config(repo, authored=False))

    assert rendered_contexts[0]["bluesky_devices"] is False
    assert not DEVICES.exists()


def test_other_services_never_stage_a_device_file(repo, rendered_contexts):
    """Only the bluesky service directory gets a device file.

    The staging is keyed on the service directory name, so a sibling service
    rendered from the same config must come away with the flag false and
    nothing written into its build context.
    """
    _run_full(_devices_config(repo, authored=True))

    assert rendered_contexts[0]["bluesky_devices"] is False
    assert not (Path("build") / "services" / "bluesky_web" / "bluesky_devices.yml").exists()


# --- the web terminals' copy ------------------------------------------------------------------

WEB_SNAPSHOT = Path("build") / "web_terminals" / "channels.json"


def test_the_web_terminal_snapshot_is_the_sorted_addresses(repo):
    """``osprey build`` stages the per-user CANOPY panel's catalog under build/web_terminals."""
    from osprey.deployment.compose_generator import (
        WEB_TERMINAL_CHANNEL_SNAPSHOT,
        stage_web_terminal_channel_snapshot,
    )

    assert Path("build") / WEB_TERMINAL_CHANNEL_SNAPSHOT == WEB_SNAPSHOT
    assert stage_web_terminal_channel_snapshot(_config(repo, _facility_file(repo)), "build") is True
    assert json.loads(WEB_SNAPSHOT.read_text()) == ["SR:BPM:01:X", "SR:BPM:02:X"]


def test_the_web_terminal_snapshot_matches_the_sidecar_copy(repo):
    """One decision, one artifact: the panel and the sidecar suggest the same addresses."""
    from osprey.deployment.compose_generator import stage_web_terminal_channel_snapshot

    config = _config(repo, _facility_file(repo))
    _run_full(config)
    stage_web_terminal_channel_snapshot(config, "build")
    assert WEB_SNAPSHOT.read_bytes() == SNAPSHOT.read_bytes()


def test_a_stale_web_terminal_snapshot_is_removed_when_the_decision_is_false(repo):
    from osprey.deployment.compose_generator import stage_web_terminal_channel_snapshot

    WEB_SNAPSHOT.parent.mkdir(parents=True)
    WEB_SNAPSHOT.write_text('["SR:OLD:CHANNEL"]')
    assert stage_web_terminal_channel_snapshot(_config(repo), "build") is False
    assert not WEB_SNAPSHOT.exists()


def test_no_decision_no_web_terminal_snapshot(repo):
    from osprey.deployment.compose_generator import stage_web_terminal_channel_snapshot

    assert stage_web_terminal_channel_snapshot(_config(repo), "build") is False
    assert not WEB_SNAPSHOT.exists()


def test_the_build_stages_the_web_terminal_snapshot_inside_the_compose_render():
    """``_render_compose_files`` calls the stager right after the services render."""
    import inspect

    from osprey.cli import build_cmd

    source = inspect.getsource(build_cmd._render_compose_files)
    prepare = source.index("prepare_compose_files(")
    stage = source.index("stage_web_terminal_channel_snapshot(config, zones.stage)")
    assert prepare < stage
