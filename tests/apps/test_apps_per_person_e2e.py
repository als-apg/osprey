"""One application shown to one person: ``osprey build`` end to end.

The deployment is ``fixtures/six_logins`` (alice ``readwrite``, bob
``readonly``, carol ``admin``, three shared logins, password sign-in) with the
packaged example facility and one more application, ``knob``: a panel, a tool
server and a skill. Its manifest is written here, so it always declares the
current contract; its skill is ``fixtures/apps_per_person/knob``.

The knob's root line names the host, the readwrite tier and one readonly card,
bob, with his panel hidden and his own access set::

    apps:
      knob:
        shown: [host, tier:readwrite, bob]
        panel_hidden: {bob: true}
        access: {tier:readwrite: [self], bob: [self, tier:admin]}

Bob's card leaves the readonly base for a group of its own. The module builds
that deployment, the same deployment without bob on the line, the same without
``host`` on the line, and the same with one more readonly card nobody names,
and compares what each build rendered.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

import osprey
from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_deploy import deployment_render_groups
from osprey.cli.profile_cmd import profile
from osprey.cli.templates.preset_data import FACILITIES_DIRNAME, FACILITY_DATA_DIRNAME
from osprey.deployment.web_terminals.render_naming import render_project
from osprey.deployment.web_terminals.roster import resolve_cards
from osprey.profiles.web_panels import panel_spec_enabled
from tests.apps._contract import with_contract
from tests.cli._lifecycle_build import invoke_build, rendered_config

FIXTURES = Path(__file__).parent / "fixtures"
DEPLOYMENT = FIXTURES / "six_logins"
SIX_LOGINS_APP = FIXTURES / "controls_admin_like"
KNOB_FIXTURE = FIXTURES / "apps_per_person" / "knob"
FACILITY = Path(osprey.__file__).parent / "templates" / FACILITIES_DIRNAME / "example"

PROJECT = "six-logins"
SIX_LOGINS_APP_NAME = "controls-admin-like"
APP = "knob"
SKILL = "knob-tune"

#: The knob: a panel, a tool server shown with the panel, and a skill.
KNOB: dict[str, Any] = with_contract(
    {
        "name": APP,
        "containers": {
            APP: {
                "runtime": "osprey",
                "command": ["python", "-m", "knob_app.server"],
                "health": "/health",
            },
        },
        "panel": {
            "label": "Knob",
            "container": APP,
            "agent_routes": [["GET", "/api/state"]],
            "roster_grant": {},
        },
        "tools": {"module": "knob_app.tools", "shown_when": "panel", "read": ["knob_read"]},
        "skills": [SKILL],
    }
)

#: The line under test: the host, the readwrite tier and bob.
LINE: dict[str, Any] = {
    "shown": ["host", "tier:readwrite", "bob"],
    "panel_hidden": {"bob": True},
    "access": {"tier:readwrite": ["self"], "bob": ["self", "tier:admin"]},
}

#: The same line without bob: no member key may name a card the line does not show.
LINE_WITHOUT_BOB: dict[str, Any] = {
    "shown": ["host", "tier:readwrite"],
    "access": {"tier:readwrite": ["self"]},
}

#: The same line without the host.
LINE_WITHOUT_HOST: dict[str, Any] = {**LINE, "shown": ["tier:readwrite", "bob"]}

#: Bob's group: the readonly tier plus the knob, panel hidden, his own access set.
BOB_GROUP_PREFIX = "readonly-knob-hidden-a"

BASE_RENDERS = ("readonly", "readwrite", "admin")
SHARED_RENDERS = ("controls", "knowledge", "logbook")

#: One more readonly card the line does not name.
DAVE = {"name": "dave", "index": 3, "tier": "readonly"}


# --- assembly -------------------------------------------------------------------


def _assemble(parent: Path, line: dict[str, Any], *, extra_users: tuple[dict, ...] = ()) -> Path:
    """The six_logins deployment with the knob and *line*, not yet built."""
    root = parent / PROJECT
    shutil.copytree(DEPLOYMENT, root)
    shutil.copytree(SIX_LOGINS_APP, root / "apps" / SIX_LOGINS_APP_NAME)
    shutil.copytree(KNOB_FIXTURE, root / "apps" / APP)
    (root / "apps" / APP / "app.yml").write_text(
        yaml.safe_dump(copy.deepcopy(KNOB), sort_keys=False), encoding="utf-8"
    )
    # This deployment runs no logbook database, so the facility's logbook
    # vocabulary, which would switch its consumers on, is left out.
    shutil.copytree(FACILITY, root / FACILITY_DATA_DIRNAME, ignore=shutil.ignore_patterns("ariel"))
    profile_path = root / "profile.yml"
    document = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    document["apps"][APP] = copy.deepcopy(line)
    document["config"]["modules.web_terminals"]["users"].extend(copy.deepcopy(list(extra_users)))
    profile_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return root


def _built(parent: Path, line: dict[str, Any], **kwargs: Any) -> Path:
    root = _assemble(parent, line, **kwargs)
    result = invoke_build(root)
    assert result.exit_code == 0, result.output
    return root


@pytest.fixture(scope="module")
def named(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The deployment with bob on the knob's line, built."""
    return _built(tmp_path_factory.mktemp("named"), LINE)


@pytest.fixture(scope="module")
def unnamed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same deployment with bob left off the line, built."""
    return _built(tmp_path_factory.mktemp("unnamed"), LINE_WITHOUT_BOB)


@pytest.fixture(scope="module")
def hostless(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same deployment with ``host`` left off the line, built."""
    return _built(tmp_path_factory.mktemp("hostless"), LINE_WITHOUT_HOST)


@pytest.fixture(scope="module")
def with_dave(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The named deployment with one more readonly card the line does not name, built."""
    return _built(tmp_path_factory.mktemp("dave"), LINE, extra_users=(DAVE,))


# --- reading a build ------------------------------------------------------------


def _catalog(repo: Path) -> dict[str, Any]:
    return rendered_config(repo)["modules"]["web_terminals"]["renders"]


def _bob_group(repo: Path) -> str:
    (name,) = [n for n, entry in _catalog(repo).items() if entry.get("cards") == ["bob"]]
    return name


def _render_dir(repo: Path, render: str | None) -> Path:
    if render is None:
        return repo / "build"
    _, project_path = render_project(PROJECT, render)
    return repo / project_path


def _config(repo: Path, render: str | None) -> dict[str, Any]:
    if render is None:
        return rendered_config(repo)
    path = _render_dir(repo, render) / "config.yml"
    config: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return config


def _panel(repo: Path, render: str | None) -> dict[str, Any]:
    panels = (_config(repo, render).get("web") or {}).get("panels") or {}
    return panels.get(APP) or {"enabled": False}


def _servers(repo: Path, render: str | None) -> dict[str, Any]:
    path = _render_dir(repo, render) / ".mcp.json"
    return json.loads(path.read_text(encoding="utf-8")).get("mcpServers") or {}


def _skill(repo: Path, render: str | None) -> Path:
    return _render_dir(repo, render) / ".claude" / "skills" / SKILL / "SKILL.md"


def _access(repo: Path, render: str) -> frozenset[str] | None:
    """The identities the render's knob panel admits; ``None`` when it states none."""
    access = _panel(repo, render).get("access")
    if access is None:
        return None
    if isinstance(access, str):
        access = json.loads(access)
    return frozenset(access)


#: The build manifest records when it was written and a hash of the whole input
#: profile, which differs between two builds by construction; every file it
#: hashes is compared on its own.
BUILD_MANIFEST = ".osprey-manifest.json"


#: The file a render records each setting's source in.
SETTINGS_SOURCES = "settings-sources.json"


def _tree(repo: Path, render: str) -> dict[str, bytes]:
    """Every file a render holds, by relative path, with the repo's path written ``<repo>``.

    A render names its repo's absolute path (permission rules, data paths), and
    two builds live in two directories. The settings sources name the line of
    ``profile.yml`` each key was set on, and the app line under test moves those
    lines, so each source is compared by its file alone.
    """
    directory = _render_dir(repo, render)
    roots = sorted({str(repo), str(repo.resolve())}, key=len, reverse=True)
    tree: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == BUILD_MANIFEST:
            continue
        content = path.read_bytes()
        for root in roots:
            content = content.replace(root.encode(), b"<repo>")
        if path.name == SETTINGS_SOURCES:
            content = re.sub(rb'("[^"\n]+\.yml):\d+"', rb'\1"', content)
        tree[str(path.relative_to(directory))] = content
    return tree


# --- the named card's group -----------------------------------------------------


def test_bob_renders_a_group_of_the_readonly_tier(named: Path) -> None:
    group = _bob_group(named)

    assert group.startswith(BOB_GROUP_PREFIX)
    entry = _catalog(named)[group]
    assert entry["kind"] == "group"
    assert entry["tier"] == "readonly"
    assert entry["build_profile"] == "tiers/readonly.yml"
    assert _catalog(named)["readonly"]["cards"] == []


def test_bobs_group_render_carries_the_panel_hidden_the_server_and_the_skill(
    named: Path,
) -> None:
    group = _bob_group(named)

    panel = _panel(named, group)
    assert panel_spec_enabled(panel)
    assert panel.get("hidden") is True
    assert APP in _servers(named, group)
    assert (
        _skill(named, group).read_bytes()
        == (KNOB_FIXTURE / "skills" / SKILL / "SKILL.md").read_bytes()
    )


def test_the_readwrite_base_carries_the_knob_and_the_other_bases_do_not(named: Path) -> None:
    assert panel_spec_enabled(_panel(named, "readwrite"))
    assert _panel(named, "readwrite").get("hidden") is not True
    assert APP in _servers(named, "readwrite")
    assert _skill(named, "readwrite").is_file()
    for render in ("readonly", "admin", *SHARED_RENDERS):
        assert not panel_spec_enabled(_panel(named, render)), render
        assert APP not in _servers(named, render), render
        assert not _skill(named, render).exists(), render


# --- the base renders do not change ---------------------------------------------


@pytest.mark.parametrize("render", [*BASE_RENDERS, *SHARED_RENDERS])
def test_every_base_render_is_the_one_a_build_without_bob_makes(
    named: Path, unnamed: Path, render: str
) -> None:
    assert _tree(named, render) == _tree(unnamed, render)


def test_the_build_without_bob_renders_no_group(named: Path, unnamed: Path) -> None:
    group = _bob_group(named)

    assert not _render_dir(unnamed, group).exists()
    assert set(_catalog(named)) - set(_catalog(unnamed)) == {group}
    assert _catalog(unnamed)["readonly"]["cards"] == ["bob"]


# --- the host ---------------------------------------------------------------------


def test_the_host_shows_the_knob_while_host_is_on_the_line(named: Path) -> None:
    assert panel_spec_enabled(_panel(named, None))
    assert APP in _servers(named, None)
    assert _skill(named, None).is_file()


def test_the_host_drops_the_knob_once_host_leaves_the_line(named: Path, hostless: Path) -> None:
    assert not panel_spec_enabled(_panel(hostless, None))
    assert APP not in _servers(hostless, None)
    assert not _skill(hostless, None).exists()
    # The cards' renders are the ones the line with the host renders.
    assert set(_catalog(hostless)) == set(_catalog(named))
    for render in (*BASE_RENDERS, _bob_group(named)):
        assert _tree(hostless, render) == _tree(named, render), render


# --- names --------------------------------------------------------------------------


def test_an_unrelated_card_changes_no_render_name(named: Path, with_dave: Path) -> None:
    before, after = _catalog(named), _catalog(with_dave)

    assert set(after) == set(before)
    assert _bob_group(with_dave) == _bob_group(named)
    assert after["readonly"]["cards"] == ["dave"]
    for name, entry in before.items():
        assert after[name]["project"] == entry["project"], name
        assert after[name]["kind"] == entry["kind"], name


# --- access ---------------------------------------------------------------------------


def test_self_on_the_readwrite_tier_admits_its_cards(named: Path) -> None:
    assert _access(named, "readwrite") == {"user:alice"}


def test_bobs_self_and_tier_set_admits_his_tier_and_the_admin_tier(named: Path) -> None:
    assert _access(named, _bob_group(named)) == {"user:bob", "user:carol"}


def test_self_admits_every_card_of_the_tier_including_one_the_line_does_not_name(
    with_dave: Path,
) -> None:
    assert _access(with_dave, _bob_group(with_dave)) == {"user:bob", "user:dave", "user:carol"}
    assert _access(with_dave, "readwrite") == {"user:alice"}


def test_the_readwrite_access_set_is_the_same_with_or_without_bob(
    named: Path, unnamed: Path
) -> None:
    assert _access(named, "readwrite") == _access(unnamed, "readwrite")


# --- the renders listing -----------------------------------------------------------------


def _rows(repo: Path) -> list[dict[str, Any]]:
    result = CliRunner().invoke(profile, ["renders", "--json", "--repo", str(repo)])
    assert result.exit_code == 0, result.output
    rows: list[dict[str, Any]] = json.loads(result.stdout)
    return rows


def _card_images(repo: Path, source: str) -> dict[str, str]:
    """The image :func:`resolve_cards` gives each card's render under *source*."""
    from osprey.cli.build_cmd import profile_model_call_view

    resolved, _ = resolve_build_profile(repo / "profile.yml", None)
    view = profile_model_call_view(resolved, repo, groups=deployment_render_groups(repo))
    web_terminals = dict(view["modules"]["web_terminals"], image_source=source)
    cards = resolve_cards(
        web_terminals, view.get("registry") or {}, project_name=resolved.project_name
    )
    return {card["name"]: card["image"] for card in cards}


def test_the_renders_listing_names_every_built_render(named: Path) -> None:
    rows = {row["name"]: row for row in _rows(named)}

    assert set(_catalog(named)) <= set(rows)
    for name, entry in _catalog(named).items():
        assert rows[name]["build_context"] == entry["project_path"], name
        assert (named / rows[name]["build_context"] / "config.yml").is_file(), name
    assert rows[_bob_group(named)]["kind"] == "derived"
    assert rows[_bob_group(named)]["cards"] == ["bob"]


def test_the_renders_listing_names_each_cards_image(named: Path) -> None:
    rows = _rows(named)
    local, registry = _card_images(named, "local"), _card_images(named, "registry")

    listed = {card for row in rows for card in row["cards"]}
    assert {"alice", "bob", "carol", *SHARED_RENDERS} <= listed
    for row in rows:
        for card in row["cards"]:
            assert row["local_image"] == local[card], card
            assert row["registry_image"] == registry[card], card
