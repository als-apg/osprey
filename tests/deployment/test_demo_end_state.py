"""The shipped demo, built, against every row of its end state.

The demo is one root profile plus tier deltas and complete app
files. Built, it is a host render and one render per tier and app; every
consumer downstream reads ONE model of it:

    cards      = roster_entries(): the people, then one card per shared app
    served set = every card's render ∪ default_tier ∪ every role's tier
                 ∪ dispatch.tier
    reach      = per served render, a predicate over its rendered config.yml;
                 the render's kind is never asked
    privilege  = read off the composed render; an app render holds none, even
                 on a host that opens every deployment-editing door
    images     = one build per served render
    old words  = no retired key survives into any rendered config

Every row here reads a repo ``osprey build`` actually wrote — never a hand-built
config — so a consumer that drifts from the model fails here, on the deployment
people run. The host with every door open is the exemplar of what ``osprey init
--preset demo`` emits (``tests/fixtures/lifecycle_repo.py``).
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.apps.rules import deployment_packages
from osprey.deployment import container_lifecycle
from osprey.deployment.compose_generator import _dispatch_worker_corpus_mounts
from osprey.deployment.web_terminals import env_production, render_images, roster
from osprey.deployment.web_terminals.artifacts import (
    config_is_settings_admin,
    resolve_render_inputs,
)
from osprey.deployment.web_terminals.env_production import ensure_env_production
from osprey.deployment.web_terminals.lint import lint_shared_render, lint_web_terminals
from osprey.deployment.web_terminals.render_naming import RENDER_KIND_SHARED
from osprey.deployment.web_terminals.roster import (
    ALL_PRIVILEGES,
    config_archiver_ca_bundles,
    config_archiver_credential_envs,
    config_channel_directory_ca_bundles,
    config_channel_directory_credential_envs,
    config_needs_ariel_mirror,
    config_needs_ariel_password,
    config_needs_dispatcher_token,
    config_needs_facility_bundle,
    config_needs_graphdb_password,
    config_needs_launch_token_for,
    config_needs_phoebus_handles,
    config_stop_period,
    resolve_cards,
    roster_entries,
    served_renders,
    tier_privileges,
)
from osprey.deployment.wheel_build import DEPLOYMENT_PACKAGES_DIRNAME
from tests._builds import copy_build
from tests.cli._lifecycle_build import invoke_build
from tests.fixtures.lifecycle_repo import LISTED_APP, build_exemplar_repo, preserved_environ

#: Each fixture reads a real build of the flagship preset — seconds, not
#: milliseconds — because the end state is a property of what a build writes.
pytestmark = pytest.mark.slow

#: The doors a host may open, as ``osprey set`` spells them: the setup
#: tool (an empty deny list), the admin login's switches and the raw terminal.
OPEN_DOORS = (
    "config.claude_code.permissions.deny=[]",
    "config.web.config_panel.enabled=true",
    "config.web.terminal=true",
)

#: The served set of the shipped demo: its three tiers and its
#: three shared apps.
SERVED = {"readwrite", "readonly", "admin", "logbook", "knowledge", "channel-finder"}
APPS = ("logbook", "knowledge", "channel-finder")

#: Keys no rendered config may carry once the old vocabulary is retired.
RETIRED_KEYS = frozenset(
    {
        "personas",  # retired-spelling
        "default_persona",  # retired-spelling
        "persona",  # retired-spelling
    }
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _init(repo: Path, *sets: str) -> Any:
    """``osprey init`` the flagship preset into *repo* with ``--set`` overrides."""
    from osprey.cli.init_cmd import init

    args = [str(repo), "--preset", "demo", "--no-git"]
    for assignment in sets:
        args += ["--set", assignment]
    return CliRunner().invoke(init, args)


def _host(repo: Path) -> dict:
    """The deployment's own render — what every host-side reader runs against."""
    return _load(repo / "build" / "config.yml")


def _render_config(repo: Path, render: roster.ServedRender) -> dict:
    """A served render's rendered ``config.yml``, joined through its projection entry."""
    assert render.project_path is not None, render
    return _load(repo / render.project_path / "config.yml")


def _render_hooks(repo: Path, render: roster.ServedRender) -> list[str]:
    """The hook selection a render was built with, read off its installed hooks."""
    hooks_dir = repo / render.project_path / ".claude" / "hooks"
    return sorted(
        path.stem.removeprefix("osprey_").replace("_", "-")
        for path in hooks_dir.glob("osprey_*.py")
    )


def _keys(node: Any) -> Iterator[str]:
    """Every mapping key anywhere under *node*, lists included."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _keys(item)


def _grants(config: dict, repo: Path) -> dict[str, Any]:
    """The per-render grant sets of :func:`resolve_render_inputs`."""
    inputs = resolve_render_inputs(config, repo)
    return {key: value for key, value in inputs.items() if key.endswith("_renders")}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stack(built_demo) -> Path:
    """The flagship preset as shipped: the run's shared, read-only build (``tests/_builds.py``)."""
    return built_demo.repo


@pytest.fixture(scope="module")
def config(stack: Path) -> dict:
    return _host(stack)


@pytest.fixture(scope="module")
def served(config: dict) -> dict[str, roster.ServedRender]:
    renders = served_renders(config, strict=True)
    assert None not in renders.values(), renders
    return renders


@pytest.fixture(scope="module")
def open_stack(tmp_path_factory) -> Path:
    """The flagship's tiers and apps with every deployment-editing door opened on the host.

    The headless dispatch worker has no approver, so a build refuses a
    ``dispatch.tier`` whose render holds an open door — and the bundled
    ``readonly`` tier is a delta over the host, so it inherits the doors. This
    deployment therefore runs its worker on its own render (``dispatch.tier``
    unset); the refusal itself is pinned by
    :func:`test_open_doors_refuse_a_headless_tier`.
    """
    from osprey.cli.main import cli

    with preserved_environ():
        repo = build_exemplar_repo(tmp_path_factory.mktemp("end-state-open") / "my-facility")
        opened = CliRunner().invoke(
            cli, ["set", "--repo", str(repo), *OPEN_DOORS, "dispatch.tier=null"]
        )
        assert opened.exit_code == 0, opened.output
        built = invoke_build(repo)
    assert built.exit_code == 0, built.output
    return repo


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def test_cards(config: dict) -> None:
    """The people in roster order, then one card per shared app in ``shared:`` order."""
    cards = roster_entries(config["modules"]["web_terminals"])
    assert [card["name"] for card in cards] == [
        "alice",
        "bob",
        "carol",
        "logbook",
        "knowledge",
        "channel-finder",
    ]
    assert [card["name"] for card in cards if card.get("kind") == "app"] == list(APPS)


def test_served_set(config: dict, served: dict[str, roster.ServedRender]) -> None:
    """The served set is every card's render, the default tier, every role's
    tier and the dispatch tier — each read straight off the built config."""
    assert set(served) == SERVED

    web_terminals = config["modules"]["web_terminals"]
    cards = resolve_cards(web_terminals, config.get("registry") or {}, strict=True)
    roles = ((web_terminals.get("authorization") or {}).get("roles")) or {}
    expected = (
        {card["render"] for card in cards}
        | {web_terminals["default_tier"]}
        | {role["tier"] for role in roles.values()}
        | {config["services"]["dispatch_worker"]["tier"]}
    )
    assert set(served) == expected


def test_one_list(
    stack: Path,
    served: dict[str, roster.ServedRender],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Grants, the env write, the image build and lint each walk exactly the served set."""
    # The env write adds files to the repo, so it runs on a copy of the shared build.
    stack = copy_build(stack, tmp_path)
    config = _host(stack)
    paths = {render.project_path: name for name, render in served.items()}

    roster_seen: list[str] = []
    real_rendered_config_file = roster.rendered_config_file

    def record_roster(project_root, project_path, layer_root=None):
        roster_seen.append(paths.get(project_path, project_path))
        return real_rendered_config_file(project_root, project_path, layer_root)

    env_seen: list[str] = []
    real_render_config_yml = env_production._render_config_yml

    def record_env(project_root, render):
        env_seen.append(render.name)
        return real_render_config_yml(project_root, render)

    built_tags: list[str] = []
    monkeypatch.setattr(roster, "rendered_config_file", record_roster)
    monkeypatch.setattr(env_production, "_render_config_yml", record_env)
    monkeypatch.setattr(render_images, "get_runtime_command", lambda config: ["docker"])
    monkeypatch.setattr(
        render_images,
        "_render_image_build_cmd",
        lambda runtime, context, tag, *rest: ["docker", "build", tag],
    )
    monkeypatch.setattr(render_images, "run_captured", lambda cmd, **kw: built_tags.append(cmd[-1]))
    deployments: list[Path] = []
    monkeypatch.setattr(
        container_lifecycle,
        "build_deployment_image",
        lambda config, dev_mode, env, context: deployments.append(Path(context)),
    )

    # The grant walk.
    resolve_render_inputs(config, stack)
    assert set(roster_seen) == SERVED

    # The env write. A placeholder provider key lets the env chain pass the
    # deploy's required-variable check; no value is ever asserted on.
    with (stack / ".env").open("a", encoding="utf-8") as fh:
        fh.write("\nANTHROPIC_API_KEY=placeholder-not-a-key\n")
    ensure_env_production(config, stack)
    assert set(env_seen) == SERVED

    # The image build, dry: the deployment's image once, from its own container
    # repo, then one local image per served render on top of it.
    cards = resolve_cards(config["modules"]["web_terminals"], config.get("registry") or {})
    monkeypatch.chdir(stack)
    render_images.build_render_images(config, cards, False, dict(os.environ))
    projects = {render.project for render in served.values()}
    assert sorted(built_tags) == sorted(f"{project}:local" for project in projects)
    assert [context.name for context in deployments] == [config["project_name"]]

    # Lint's per-render reader at the rendered altitude.
    roster_seen.clear()
    findings = lint_web_terminals(config, project_root=stack)
    assert set(roster_seen) == SERVED
    assert [f for f in findings if f.severity == "error"] == []


def test_reach(stack: Path, config: dict, served: dict[str, roster.ServedRender]) -> None:
    """Every grant is its predicate over each served render's rendered config."""
    grants = _grants(config, stack)
    configs = {name: _render_config(stack, render) for name, render in served.items()}

    predicates = {
        "dispatcher_renders": config_needs_dispatcher_token,
        "ariel_renders": config_needs_ariel_password,
        "graphdb_renders": config_needs_graphdb_password,
        "facility_bundle_renders": config_needs_facility_bundle,
        "ariel_mirror_renders": config_needs_ariel_mirror,
        "phoebus_handle_renders": config_needs_phoebus_handles,
        "archiver_credential_renders": lambda cfg: bool(config_archiver_credential_envs(cfg)),
        "archiver_ca_bundle_renders": lambda cfg: bool(config_archiver_ca_bundles(cfg)),
        "channel_directory_credential_renders": lambda cfg: bool(
            config_channel_directory_credential_envs(cfg)
        ),
        "channel_directory_ca_bundle_renders": lambda cfg: bool(
            config_channel_directory_ca_bundles(cfg)
        ),
        "stop_grace_renders": lambda cfg: config_stop_period(cfg) > 0,
        "canopy_renders": lambda cfg: roster.config_declares_panel(cfg, "canopy"),
        "settings_admin_renders": config_is_settings_admin,
    }
    keyed = {"launch_token_renders", "application_token_renders"}
    assert set(predicates) | keyed == set(grants)
    for grant, predicate in predicates.items():
        for name, render_config in configs.items():
            assert (name in grants[grant]) == bool(predicate(render_config)), (grant, name)
    for name, period in grants["stop_grace_renders"].items():
        assert period == config_stop_period(configs[name]), name
    for lane in roster.LANE_KEYS:
        entitled = grants["launch_token_renders"].get(lane, set())
        for name, render_config in configs.items():
            assert (name in entitled) == config_needs_launch_token_for(render_config, lane), (
                lane,
                name,
            )
    # An application token is granted to exactly the renders whose rendered
    # config serves that application's panel under its launch_token_env; the
    # flagship projects none, so the map is empty and the loop proves that.
    for token_env, entitled in grants["application_token_renders"].items():
        for name, render_config in configs.items():
            panels = ((render_config.get("web") or {}).get("panels") or {}).values()
            holds = any((block or {}).get("launch_token_env") == token_env for block in panels)
            assert (name in entitled) == holds, (token_env, name)

    # The kind is never asked: the projection with every ``kind`` removed
    # grants exactly the same.
    unkinded = copy.deepcopy(config)
    for entry in unkinded["modules"]["web_terminals"]["renders"].values():
        entry.pop("kind", None)
    assert _grants(unkinded, stack) == grants

    # An app reaches the corpora it reads: the logbook holds the graph store,
    # the facility bundle and the ARIEL mirror.
    for grant in ("graphdb_renders", "facility_bundle_renders", "ariel_mirror_renders"):
        assert "logbook" in grants[grant], grant

    # The dispatch worker mounts the bundle and the mirror exactly when its
    # tier is granted them; the flagship's readonly worker needs both.
    worker_tier = config["services"]["dispatch_worker"]["tier"]
    assert worker_tier == "readonly"
    with contextlib.chdir(stack):
        mounts = _dispatch_worker_corpus_mounts(config, "services/dispatch_worker")
    assert mounts is not None
    assert (mounts["bundle"] is not None) == (worker_tier in grants["facility_bundle_renders"])
    assert (mounts["mirror"] is not None) == (worker_tier in grants["ariel_mirror_renders"])
    assert mounts["bundle"] is not None and mounts["mirror"] is not None

    compose = _load(stack / "build" / "services" / "dispatch_worker" / "docker-compose.yml")
    volumes = compose["services"]["dispatch-worker-1"]["volumes"]
    for mount in (mounts["bundle"], mounts["mirror"]):
        assert f"{mount['source']}:{mount['target']}" in volumes, mount


def test_open_doors_refuse_a_headless_tier(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Opening the host's doors is accepted at init, and a build then refuses
    to run the headless worker on a tier that inherited them."""
    from osprey.cli.build_cmd import build

    repo = tmp_path / "my-facility"
    created = _init(repo, *OPEN_DOORS)
    assert created.exit_code == 0, created.output
    built = CliRunner().invoke(build, ["--repo", str(repo), "--skip-deps", "--skip-lifecycle"])
    assert built.exit_code != 0
    assert "dispatch.tier 'readonly'" in caplog.text
    assert "no approver" in caplog.text


def test_privilege(stack: Path, served: dict[str, roster.ServedRender], open_stack: Path) -> None:
    """A shared login's render holds no deployment-editing door, even on a host that
    opens them all; the admin tier keeps what it held."""
    open_served = served_renders(_host(open_stack), strict=True)
    assert set(open_served) == SERVED
    assert None not in open_served.values()

    for app in APPS:
        render = open_served[app]
        assert render.kind == RENDER_KIND_SHARED, app
        app_config = _render_config(open_stack, render)
        assert tier_privileges(app_config) == (), app
        document = {"hooks": _render_hooks(open_stack, render), "config": app_config}
        assert lint_shared_render(document) == [], app

    # The doors really are open on the host's tiers, so the app result above is
    # the composer closing them, not a host that never opened them.
    for tier in ("readwrite", "readonly", "admin"):
        assert tier_privileges(_render_config(open_stack, open_served[tier])) == ALL_PRIVILEGES

    shipped_admin = tier_privileges(_render_config(stack, served["admin"]))
    assert shipped_admin == ALL_PRIVILEGES
    assert tier_privileges(_render_config(open_stack, open_served["admin"])) == shipped_admin


def test_no_retired_key(stack: Path, config: dict, served: dict[str, roster.ServedRender]) -> None:
    """No retired key survives into the host render or any served render."""
    documents = {"build/config.yml": config}
    documents.update(
        {render.project_path: _render_config(stack, render) for render in served.values()}
    )
    for where, document in documents.items():
        assert RETIRED_KEYS.isdisjoint(_keys(document)), where


# --- an application on the preset --------------------------------------------------------------
#
# The preset turns no application on; these read the build with the scaffold
# application added by ``osprey app new`` (``tests/_builds.py``).

APP = LISTED_APP
WRITE_TOOL = f"mcp__{APP}__set_channel"


@pytest.fixture(scope="module")
def app_stack(built_demo_app) -> Path:
    return built_demo_app.repo


@pytest.fixture(scope="module")
def app_config(app_stack: Path) -> dict:
    return _host(app_stack)


@pytest.fixture(scope="module")
def app_served(app_config: dict) -> dict[str, roster.ServedRender]:
    renders = served_renders(app_config, strict=True)
    assert None not in renders.values(), renders
    return renders


def test_the_shipped_preset_runs_only_the_bundled_panel_builder(stack: Path, config: dict) -> None:
    assert [entry.name for entry in (stack / "apps").iterdir()] == ["panel-builder"]
    assert list(config["apps"]) == ["panel-builder"]


def test_the_deployment_packages_exactly_the_example(app_stack: Path) -> None:
    profile = _load(app_stack / "profile.yml")
    # Beside the application the demo preset carries.
    assert sorted(profile["apps"]) == [APP, "panel-builder"]
    assert sorted(path.name for path in (app_stack / "apps").iterdir()) == [APP, "panel-builder"]
    assert deployment_packages(app_stack, [], apps=[APP]) == [
        app_stack / "apps" / APP / "pyproject.toml"
    ]


def test_the_build_makes_the_examples_wheel_with_its_panel_and_skill(app_stack: Path) -> None:
    """Its wheel holds the modules, the panel and the skill, no tests, and no dependency.

    A build makes the wheel whether or not it installs the venv. The full
    install of the wheel beside osprey, offline, is the ``demo-app`` case of
    ``tests/integration/test_build_boot.py``.
    """
    package = APP.replace("-", "_")
    [wheel] = (app_stack / "build" / DEPLOYMENT_PACKAGES_DIRNAME).glob(f"{package}-*.whl")
    assert wheel.name.startswith(f"{package}-0.1.0-")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = next(name for name in names if name.endswith(".dist-info/METADATA"))
        requirements = [
            line
            for line in archive.read(metadata).decode().splitlines()
            if line.startswith("Requires-Dist: ")
        ]
    assert {
        f"{package}/__init__.py",
        f"{package}/server.py",
        f"{package}/tools.py",
        f"{package}/panel/index.html",
        f"{package}/panel/panel.js",
        f"{package}/panel/panel.css",
        f"{package}/skills/{APP}/SKILL.md",
    } <= set(names)
    assert not [
        name
        for name in names
        if "/tests/" in name or "__pycache__" in name or name.endswith(".test.js")
    ]
    assert requirements == []


def test_a_skip_deps_build_records_the_example_for_the_image(app_stack: Path) -> None:
    assert f"{APP}==0.1.0" in (app_stack / "build" / "Dockerfile").read_text()


def test_the_example_runs_on_the_bridge_against_the_simulator(
    app_stack: Path, app_config: dict
) -> None:
    assert app_config["control_system"]["type"] == "virtual_accelerator"
    service = _load(app_stack / "build" / "services" / APP / "docker-compose.yml")["services"][APP]
    environment = service["environment"]

    assert "network_mode" not in service
    assert environment["EPICS_CA_NAME_SERVERS"].startswith("virtual-accelerator:")
    assert environment["EPICS_CA_AUTO_ADDR_LIST"] == "NO"
    assert "writes_enabled" not in environment
    assert environment["OSPREY_APP_STATE_DIRS"].endswith(f"var/{APP}")


def test_the_example_judges_a_write_by_the_staged_login_map(
    app_stack: Path, app_config: dict
) -> None:
    staged = _load(app_stack / "build" / "services" / APP / "config.yml")["control_system"]
    users = app_config["modules"]["web_terminals"]["users"]
    assert {user["name"] for user in users} <= set(staged["login_tiers"])


def test_the_example_is_shown_by_every_tier_and_armed_by_the_writing_ones(
    app_stack: Path, app_served: dict[str, roster.ServedRender]
) -> None:
    denies = {}
    for name in ("readonly", "readwrite", "admin"):
        render = app_served[name]
        panel = _render_config(app_stack, render)["web"]["panels"][APP]
        methods = {route["method"] for route in panel["agent_routes"]}
        assert ("POST" in methods) is (name != "readonly"), name
        assert ("launch_token_env" in panel) is (name != "readonly"), name
        settings = json.loads(
            (app_stack / render.project_path / ".claude/settings.json").read_text()
        )
        denies[name] = WRITE_TOOL in settings["permissions"]["deny"]
    assert denies == {"readonly": True, "readwrite": False, "admin": False}


@pytest.mark.parametrize("login", ["logbook", "knowledge", "channel-finder"])
def test_a_shared_login_does_not_show_the_example(
    app_stack: Path, app_served: dict[str, roster.ServedRender], login: str
) -> None:
    render = _render_config(app_stack, app_served[login])
    assert APP not in render["web"].get("panels", {})
    assert APP not in render.get("apps", {})
