"""The entries that carry who sees each app to its one line in ``profile.yml``.

``app-lines-to-shown`` must leave every render with the apps it had. The
selection tables below are literals captured once from the loader that read
login-file ``apps:`` (``osprey.apps.loader.check_deployment``, run on the
fixture ``tests/cli/fixtures/revalidate_apps_before/``), never computed by the
step. Each row is ``(shown, panel_hidden, access)`` with ``access`` the expanded
wire value; an app a render does not show is ``(False, False, None)``.

What the step cannot carry it leaves in every file, byte for byte, and
``app-lines-to-shown-by-hand`` names each place.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.apps.loader import ROOT_LOGIN, check_deployment
from osprey.cli.build_profile_merge import resolve_profile_document, shared_login_names
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    current_deployment_format,
    write_deployment_stamp,
)
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import apply_step, write_files

plan = load_entry_function(DEPLOYMENT_ENTRIES / "014-app-lines-to-shown" / "step.py", "plan")
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "025-app-lines-to-shown-by-hand" / "check.py", "remaining"
)

FIXTURE = Path(__file__).parents[1] / "cli" / "fixtures" / "revalidate_apps_before"

BOB_CAROL = '["user:bob","user:carol"]'

#: The selection with no variant, by login (tier file, or ``profile.yml`` for
#: the host render).
BEFORE: dict[str, dict[str, tuple[bool, bool, Any]]] = {
    "admin": {
        "beta-like": (True, True, BOB_CAROL),
        "controls-admin-like": (True, False, None),
        "delta-like": (True, True, None),
        "gamma-like": (False, False, None),
    },
    "controls": {
        "beta-like": (True, True, BOB_CAROL),
        "controls-admin-like": (True, False, None),
        "delta-like": (False, False, None),
        "gamma-like": (False, False, None),
    },
    "knowledge": {
        "beta-like": (True, True, BOB_CAROL),
        "controls-admin-like": (False, False, None),
        "delta-like": (False, False, None),
        "gamma-like": (False, False, None),
    },
    "logbook": {
        "beta-like": (True, True, BOB_CAROL),
        "controls-admin-like": (False, False, None),
        "delta-like": (False, False, None),
        "gamma-like": (True, False, '["user:carol"]'),
    },
    "profile.yml": {
        "beta-like": (True, True, BOB_CAROL),
        "controls-admin-like": (True, False, None),
        "delta-like": (True, True, None),
        "gamma-like": (False, False, None),
    },
    "readonly": {
        "beta-like": (False, False, None),
        "controls-admin-like": (True, False, None),
        "delta-like": (True, True, None),
        "gamma-like": (False, False, None),
    },
    "readwrite": {
        "beta-like": (True, False, BOB_CAROL),
        "controls-admin-like": (True, False, None),
        "delta-like": (True, True, None),
        "gamma-like": (True, False, None),
    },
}

#: The same, built with the ``lab`` variant overlay.
BEFORE_LAB: dict[str, dict[str, tuple[bool, bool, Any]]] = {
    **BEFORE,
    "logbook": {**BEFORE["logbook"], "gamma-like": (True, False, '["user:alice","user:carol"]')},
    "readwrite": {**BEFORE["readwrite"], "gamma-like": (True, False, '["user:alice"]')},
}

#: The fixture's roster cards and the tier file each runs on.
CARD_TIER = {
    "alice": "readwrite",
    "bob": "readonly",
    "carol": "admin",
    "controls": "controls",
    "knowledge": "knowledge",
    "logbook": "logbook",
}


def selections(
    root: Path, variant: str | None, cards: dict[str, str] = CARD_TIER
) -> dict[str, dict[str, tuple[bool, bool, Any]]]:
    """What each login of the fixture sees, read through the app loader."""
    setting = root / ".env.variant"
    if variant is None:
        setting.unlink(missing_ok=True)
    else:
        setting.write_text(f"OSPREY_PROFILE_VARIANT={variant}\n", encoding="utf-8")
    apps = check_deployment(root)
    renders = {ROOT_LOGIN: ROOT_LOGIN}
    for card, tier in cards.items():
        render = apps.card_render[card]
        assert renders.setdefault(tier, render) == render, f"tier {tier!r} split"
    return {
        login: {
            app: (True, bool(s.panel_hidden), s.access) if s.shown else (False, False, None)
            for app, s in sorted(apps.selections[render].apps.items())
        }
        for login, render in renders.items()
    }


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "six-logins"
    shutil.copytree(FIXTURE, root)
    return root


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")


def _make_loadable(root: Path) -> None:
    """Drop the keys of the fixture other entries retire, which the loader refuses, and stamp it."""
    for path in (root / "tiers").glob("*.yml"):
        tier = yaml.safe_load(path.read_text(encoding="utf-8"))
        kept = {k: v for k, v in tier.items() if k not in ("rules", "claude_md_template")}
        path.write_text(yaml.safe_dump(kept, sort_keys=False), encoding="utf-8")
    write_deployment_stamp(root, current_deployment_format(), release=None)


def _app(root: Path, rel: str, name: str) -> dict[str, Any]:
    return yaml.safe_load((root / rel).read_text(encoding="utf-8"))["apps"][name]


# ── Every render keeps its apps ──────────────────────────────────────────────


@pytest.mark.parametrize(("variant", "expected"), [(None, BEFORE), ("lab", BEFORE_LAB)])
def test_every_render_keeps_the_apps_it_had(
    repo: Path, variant: str | None, expected: dict[str, Any]
) -> None:
    apply_step(plan, repo)
    assert remaining(repo) == []
    _make_loadable(repo)

    assert selections(repo, variant) == expected


def test_a_shared_login_is_selected_by_its_name(repo: Path) -> None:
    apply_step(plan, repo)
    beta = _app(repo, "profile.yml", "beta-like")
    assert beta["shown"] == [
        "host",
        "tier:admin",
        "tier:readwrite",
        "controls",
        "knowledge",
        "logbook",
    ]
    assert beta["access"]["controls"] == ["tier:admin", "user:bob"]
    assert beta["access"]["logbook"] == ["tier:admin", "user:bob", "user:carol"]


def test_a_shared_list_counts_only_while_web_terminals_are_on(repo: Path) -> None:
    _replace(repo / "profile.yml", "    enabled: true\n", "    enabled: false\n")
    apply_step(plan, repo)
    assert "tier:logbook" in _app(repo, "profile.yml", "gamma-like")["shown"]


def test_an_app_without_a_shown_line_keeps_the_default(repo: Path) -> None:
    apply_step(plan, repo)
    delta = _app(repo, "profile.yml", "delta-like")
    assert delta == {"panel_hidden": {"host": True, "roster": True}}


def test_an_overlay_gets_a_whole_line(repo: Path) -> None:
    apply_step(plan, repo)
    gamma = _app(repo, "profiles/lab.yml", "gamma-like")
    assert gamma == {
        "shown": ["tier:readwrite", "logbook"],
        "access": {"roster": ["user:alice"], "logbook": ["user:alice", "user:carol"]},
    }


def test_an_overlay_line_emptied_of_its_keys_does_not_hide_the_entry_beneath(
    tmp_path: Path,
) -> None:
    """A bare ``name:`` in an overlay would replace the entry of ``profile.yml``."""
    root = write_files(
        tmp_path,
        {
            "profile.yml": "apps:\n  trim:\n    shown: true\n    config: {a: 1}\n",
            "profiles/lab.yml": "apps:\n  trim:\n    shown: true  # same\n",
        },
    )
    apply_step(plan, root)
    assert (root / "profiles/lab.yml").read_text() == "apps:\n  trim: {}\n"
    assert (root / "profile.yml").read_text() == "apps:\n  trim:\n    config: {a: 1}\n"


# ── Comments and layout ──────────────────────────────────────────────────────


def test_a_bare_root_entry_keeps_its_comment(repo: Path) -> None:
    """``gamma-like:`` with no value still has its comment above its carried line."""
    profile = repo / "profile.yml"
    _replace(profile, "  gamma-like:\n    shown: false\n", "  gamma-like:\n")
    apply_step(plan, repo)
    text = profile.read_text(encoding="utf-8")
    assert (
        "  # Hidden on the root; one tier and one shared login show it.\n"
        "  gamma-like:\n    shown: [host, roster, logbook]\n" in text
    )


@pytest.mark.parametrize(
    "mounts",
    [
        "          - {source: /tmp/a, target: /a}\n",
        "          - {source: /tmp/a, target: /a}\n          # note\n"
        "          - {source: /tmp/b, target: /b}\n",
        "          - {source: /tmp/a, target: /a}\n          # - {source: /tmp/b}\n",
    ],
    ids=["one-item", "comment-between-items", "comment-after-items"],
)
def test_a_line_after_a_list_of_flow_mappings_stays_in_its_entry(repo: Path, mounts: str) -> None:
    profile = repo / "profile.yml"
    _replace(profile, "        env: [CONTROLS_ADMIN_EXTRA]\n", "        mounts:\n" + mounts)
    apply_step(plan, repo)
    text = profile.read_text(encoding="utf-8")
    assert mounts + "    shown: [host, roster, controls]\n  # Shown everywhere," in text


def test_the_last_entry_keeps_its_line_above_the_next_top_level_comment(repo: Path) -> None:
    profile = repo / "profile.yml"
    mounts = "        mounts:\n          - {source: /tmp/a, target: /a}\n"
    _replace(
        profile,
        "  delta-like:\n    panel_hidden: true\n\nconfig:\n",
        "  delta-like:\n    services:\n      delta:\n"
        + mounts
        + "# ── The configuration ──\n# Read by every render.\nconfig:\n",
    )
    readonly = repo / "tiers" / "readonly.yml"
    text = readonly.read_text(encoding="utf-8")
    readonly.write_text(text + "  delta-like:\n    panel_hidden: true\n", encoding="utf-8")
    apply_step(plan, repo)
    assert (
        mounts + "    panel_hidden:\n      tier:readonly: true\n# ── The configuration ──\n"
        "# Read by every render.\nconfig:\n" in profile.read_text(encoding="utf-8")
    )


def test_line_ends_and_a_missing_last_newline_are_kept(tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            "profile.yml": "name: x\r\napps:\r\n  trim:\r\n    panel_hidden: true",
            "tiers/readonly.yml": "name: r\r\napps:\r\n  trim:\r\n    shown: false\r\n",
        },
    )
    apply_step(plan, root)
    assert (root / "profile.yml").read_bytes() == (
        b"name: x\r\napps:\r\n  trim:\r\n    panel_hidden:\r\n      host: true\r\n"
        b"    shown: [host]\r\n"
    )
    assert (root / "tiers/readonly.yml").read_bytes() == b"name: r\r\n"


@pytest.mark.parametrize("apps", ["apps: {trim: {shown: true}}\n", "apps:\n"])
def test_a_login_file_that_held_only_apps_stays_a_mapping(tmp_path: Path, apps: str) -> None:
    root = write_files(
        tmp_path,
        {"profile.yml": "apps:\n  trim:\n", "tiers/readonly.yml": f"# Read-only.\n{apps}"},
    )
    apply_step(plan, root)
    assert (root / "tiers/readonly.yml").read_text() == "# Read-only.\n{}\n"


# ── What is left ─────────────────────────────────────────────────────────────

_PROFILE = "name: x\napps:\n  trim:\n    shown: false\n"
_TIER = "name: r\napps:\n  trim:\n    shown: true\n"


@pytest.mark.parametrize(
    "files",
    [
        {"profile.yml": _PROFILE, "tiers/r.yml": "name: r\napps:\n  trim:\n    shown: [host]\n"},
        {"profile.yml": _PROFILE.replace("false", "'no'"), "tiers/r.yml": _TIER},
        {"profile.yml": "name: x\n", "tiers/r.yml": _TIER},
        {"profile.yml": _PROFILE, "tiers/r.yml": _TIER + "    services: {a: {}}\n"},
        {"profile.yml": _PROFILE + "  scope: &s\n    shown: true\n  view: *s\n"},
        {"profile.yml": _PROFILE + "  trim:\n    shown: true\n"},
        {"profile.yml": _PROFILE, "tiers/r.yml": _TIER, "tiers/r.yaml": _TIER},
        {"profile.yml": _PROFILE, "tiers/bad.yml": "name: 'r\napps:\n  trim:\n"},
        {"profile.yml": _PROFILE, "tiers/r.yml": "name: r\napps: [trim]\n"},
    ],
    ids=[
        "both-spellings",
        "not-a-boolean",
        "app-not-listed",
        "other-keys",
        "aliased",
        "written-twice",
        "one-login-two-files",
        "not-yaml",
        "apps-not-a-mapping",
    ],
)
def test_what_cannot_be_carried_is_left_and_named(tmp_path: Path, files: dict[str, str]) -> None:
    root = write_files(tmp_path, files)
    changed = set(apply_step(plan, root))
    left = remaining(root)
    assert left
    # A file that changed lost its own share of the work; every other keeps its bytes.
    for rel in files:
        if rel not in changed:
            assert (root / rel).read_bytes() == files[rel].encode("utf-8")
    assert changed <= {"profile.yml"}


def test_one_app_left_does_not_hold_back_another(tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            "profile.yml": _PROFILE + "  view:\n",
            "tiers/r.yml": _TIER + "    services: {a: {}}\n  view:\n    shown: false\n",
        },
    )
    apply_step(plan, root)
    assert _app(root, "profile.yml", "view") == {"shown": ["host"]}
    assert _app(root, "profile.yml", "trim") == {"shown": False}
    assert (root / "tiers/r.yml").read_text() == _TIER + "    services: {a: {}}\n"
    assert len(remaining(root)) == 2


@pytest.mark.parametrize("outside", ["link", "repository"])
def test_an_app_is_left_whole_when_one_of_its_files_is_not_this_repository(
    tmp_path: Path, outside: str
) -> None:
    root = write_files(tmp_path / "repo", {"profile.yml": _PROFILE})
    if outside == "link":
        elsewhere = write_files(tmp_path / "elsewhere", {"r.yml": _TIER})
        (root / "tiers").symlink_to(elsewhere)
    else:
        write_files(root, {"tiers/r.yml": _TIER, "tiers/.git/HEAD": "ref: refs/heads/main\n"})
    assert plan(root) == {}
    assert [sentence.split(" ")[0] for sentence in remaining(root)] == [
        "`profile.yml`",
        "`tiers/r.yml`",
    ]


def test_an_extends_base_outside_the_deployment_is_not_read(tmp_path: Path) -> None:
    write_files(tmp_path, {"base.yml": _PROFILE})
    root = write_files(tmp_path / "repo", {"profile.yml": "extends: ../base.yml\n"})
    assert plan(root) == {}
    assert remaining(root) == []


@pytest.mark.parametrize("preset", ["demo", "control_assistant"])
def test_a_shared_login_of_the_extended_preset_is_selected_by_its_name(
    repo: Path, preset: str
) -> None:
    """The profile names no shared login itself; ``demo`` makes three of the files shared."""
    profile = repo / "profile.yml"
    _replace(profile, "extends: hello-world\n", f"extends: {preset}\n")
    _replace(profile, "    shared:\n      - controls\n      - knowledge\n      - logbook\n", "")
    apply_step(plan, repo)
    assert remaining(repo) == []
    assert _app(repo, "profile.yml", "gamma-like")["shown"] == ["tier:readwrite", "logbook"]
    assert _app(repo, "profile.yml", "beta-like")["shown"] == [
        "host",
        "tier:admin",
        "tier:controls",
        "tier:readwrite",
        "knowledge",
        "logbook",
    ]


@pytest.mark.parametrize("base", ["../base.yml", "missing.yml", "[site.yml]"])
def test_every_app_is_left_while_a_base_is_not_read(tmp_path: Path, base: str) -> None:
    """The base outside hides the app from the host, which no file here says."""
    write_files(tmp_path, {"base.yml": _PROFILE})
    root = write_files(
        tmp_path / "repo",
        {"profile.yml": f"extends: {base}\napps:\n  view:\n", "tiers/r.yml": _TIER},
    )
    assert plan(root) == {}
    # The base may list the app, so the sentence does not say that nothing does.
    (sentence, unread) = remaining(root)
    assert sentence.startswith("`tiers/r.yml` line 3 still selects `apps.trim`; say who sees it")
    assert unread.startswith("`profile.yml` ") and "extend" in unread


def test_every_app_is_left_while_an_overlay_extends_a_base_of_its_own(tmp_path: Path) -> None:
    """The overlay's base replaces the one of ``profile.yml`` and is named from the root."""
    root = write_files(
        tmp_path,
        {
            "profile.yml": _PROFILE,
            "profiles/lab.yml": "extends: site/base.yml\n",
            "site/base.yml": "apps:\n  trim:\n    panel_hidden: true\n",
        },
    )
    assert plan(root) == {}
    assert [sentence.split(" ")[0] for sentence in remaining(root)] == [
        "`profile.yml`",
        "`site/base.yml`",
    ]


def test_a_file_that_is_not_utf8_is_named(tmp_path: Path) -> None:
    root = write_files(tmp_path, {"profile.yml": "apps:\n  trim:\n"})
    tier = root / "tiers" / "r.yml"
    tier.parent.mkdir()
    tier.write_bytes("name: Zürich\napps:\n  trim:\n    shown: false\n".encode("latin-1"))
    assert plan(root) == {}
    (sentence,) = remaining(root)
    assert sentence.startswith("`tiers/r.yml` is not UTF-8 text and has `apps:` on line 2; ")


# ── A login an `exclude:` takes out of the shared ones ───────────────────────

_SHARED_BLOCK = "    shared:\n      - controls\n      - knowledge\n      - logbook\n"
_EXCLUDE = "exclude:\n  config:\n    modules.web_terminals.shared: [logbook]\n"
_DAVE = "      - {name: dave, index: 3, tier: logbook}\n"

#: The roster while ``logbook`` is a person's login, which dave has.
_DAVE_TIER = {card: tier for card, tier in CARD_TIER.items() if card != "logbook"} | {
    "dave": "logbook"
}


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def _shared_in_a_base(repo: Path) -> None:
    """The fixture with its shared logins stated by a base, the way ``exclude:`` can reach."""
    profile = repo / "profile.yml"
    _replace(profile, "extends: hello-world\n", "extends: site/base.yml\n")
    _replace(profile, _SHARED_BLOCK, "")
    write_files(
        repo,
        {
            "site/base.yml": "extends: hello-world\nname: Site\nconfig:\n"
            "  modules.web_terminals.shared: [controls, knowledge, logbook]\n"
        },
    )


@pytest.mark.parametrize("again", [False, True], ids=["over-a-base", "listed-again"])
def test_a_login_the_profile_excludes_is_a_persons_in_every_build(repo: Path, again: bool) -> None:
    _shared_in_a_base(repo)
    users = "      - {name: carol, index: 2, tier: admin}\n"
    _replace(repo / "profile.yml", users, users + _DAVE)
    _append(repo / "profile.yml", _EXCLUDE)
    if again:
        _append(repo / "profiles/lab.yml", "config:\n  modules.web_terminals.shared: [logbook]\n")
    apply_step(plan, repo)
    assert remaining(repo) == []
    assert _app(repo, "profile.yml", "beta-like")["access"]["tier:logbook"] == [
        "tier:admin",
        "user:bob",
        "user:carol",
    ]
    _make_loadable(repo)
    assert selections(repo, None, _DAVE_TIER) == BEFORE
    assert selections(repo, "lab", _DAVE_TIER) == BEFORE_LAB


@pytest.mark.parametrize("excludes", ["profile.yml", "site/base.yml"])
def test_a_base_with_values_by_login_agrees_with_the_profile_above_it(
    tmp_path: Path, excludes: str
) -> None:
    """The base alone would name ``logbook`` otherwise than the profile that extends it."""
    lists = "  modules.web_terminals.shared: [logbook]\n"
    root = write_files(
        tmp_path,
        {
            "profile.yml": "extends: site/base.yml\nconfig:\n"
            "  modules.web_terminals.enabled: true\n" + (lists if "base" in excludes else ""),
            "site/base.yml": "name: Site\nconfig:\n" + lists + "apps:\n  trim:\n    shown: true\n",
            "tiers/r.yml": "name: r\n",
            "tiers/logbook.yml": "name: l\napps:\n  trim:\n    access: [self]\n",
        },
    )
    _append(root / excludes, _EXCLUDE)
    apply_step(plan, root)
    assert remaining(root) == []
    member = "tier:logbook" if excludes == "profile.yml" else "logbook"
    assert _app(root, "site/base.yml", "trim")["access"] == {member: ["self"]}
    assert "apps" not in yaml.safe_load((root / "profile.yml").read_text())


def _excluded_in_the_lab(repo: Path) -> None:
    """The lab overlay gives the logbook to dave; every other build shares it."""
    profile = repo / "profile.yml"
    _replace(profile, _SHARED_BLOCK, "")
    _replace(
        profile,
        "  modules.web_terminals:\n",
        "  modules.web_terminals.shared: [controls, knowledge, logbook]\n  modules.web_terminals:\n",
    )
    _append(
        repo / "profiles/lab.yml",
        _EXCLUDE + "config:\n  modules.web_terminals:\n    users:\n" + _DAVE,
    )


def test_a_login_only_an_overlay_excludes_has_two_names(repo: Path) -> None:
    _excluded_in_the_lab(repo)
    # Without an answer that names the login under `access`, every line can be written.
    logbook = repo / "tiers/logbook.yml"
    _replace(logbook, "    access: [user:carol]\n  beta-like:\n    access: [user:carol]\n", "")
    profile = repo / "profile.yml"
    _replace(profile, "    panel_hidden: true\n    access: [tier:admin, user:bob]\n", "")
    _replace(repo / "profiles/lab.yml", "    access: [user:alice]\n", "    shown: false\n")

    apply_step(plan, repo)
    assert remaining(repo) == []
    assert _app(repo, "profile.yml", "gamma-like")["shown"] == ["tier:readwrite", "logbook"]
    assert _app(repo, "profiles/lab.yml", "gamma-like")["shown"] == [
        "tier:logbook",
        "tier:readwrite",
    ]
    _make_loadable(repo)
    for variant, cards in ((None, CARD_TIER), ("lab", _DAVE_TIER)):
        seen = selections(repo, variant, cards)
        shown = {login for login, apps in seen.items() if apps["gamma-like"][0]}
        assert shown == {"logbook", "readwrite"}
        assert {login for login, apps in seen.items() if apps["beta-like"][0]} == (
            BEFORE.keys() - {"readonly"}
        )


def test_a_value_for_a_login_only_an_overlay_excludes_is_left(repo: Path) -> None:
    _excluded_in_the_lab(repo)
    apply_step(plan, repo)
    assert _app(repo, "profile.yml", "beta-like")["access"] == ["tier:admin", "user:bob"]
    sentence = remaining(repo)[-1]
    assert sentence.startswith(
        "`profiles/lab.yml` line 9 takes `logbook` out of `modules.web_terminals.shared` "
        "where `profiles/lab.yml` is built; "
    )
    assert "`tier:logbook` there and `logbook` in `profile.yml`" in sentence


@pytest.mark.parametrize("remedy", ["in-every-build", "in-none"])
def test_each_remedy_for_an_overlays_exclusion_builds_everywhere(repo: Path, remedy: str) -> None:
    _excluded_in_the_lab(repo)
    lab, profile = repo / "profiles/lab.yml", repo / "profile.yml"
    _replace(lab, _EXCLUDE, "")
    _replace(lab, "config:\n  modules.web_terminals:\n    users:\n" + _DAVE, "")
    cards = CARD_TIER
    if remedy == "in-every-build":
        users = "      - {name: carol, index: 2, tier: admin}\n"
        _replace(profile, users, users + _DAVE)
        _append(profile, _EXCLUDE)
        cards = _DAVE_TIER
    apply_step(plan, repo)
    assert remaining(repo) == []
    _make_loadable(repo)
    assert selections(repo, None, cards) == BEFORE
    assert selections(repo, "lab", cards) == BEFORE_LAB


_ON = "  modules.web_terminals.enabled: true\n"
_LISTS = "config:\n" + _ON + "  modules.web_terminals.shared: [knowledge, logbook]\n"
_NESTED = "config:\n  modules.web_terminals:\n    enabled: true\n    shared: [knowledge, logbook]\n"


@pytest.mark.parametrize(
    "files",
    [
        {"profile.yml": _LISTS + _EXCLUDE},
        {"profile.yml": _NESTED + _EXCLUDE},
        {"profile.yml": "extends: demo\n" + _EXCLUDE},
        {
            "profile.yml": "extends: demo\n" + _EXCLUDE,
            "profiles/lab.yml": "config:\n  modules.web_terminals.shared: [logbook, knowledge]\n",
        },
        {"profile.yml": _LISTS, "profiles/lab.yml": _EXCLUDE},
        {"profile.yml": _LISTS + _EXCLUDE, "profiles/lab.yml": _EXCLUDE.replace("log", "note")},
        {
            "profile.yml": _LISTS + _EXCLUDE,
            "profiles/lab.yml": _EXCLUDE.replace("logbook", "knowledge"),
        },
        {"profile.yml": "extends: site/base.yml\n", "site/base.yml": _LISTS + _EXCLUDE},
        {
            "profile.yml": "extends: site/base.yml\n" + _LISTS,
            "site/base.yml": _LISTS + _EXCLUDE,
            "profiles/lab.yml": _EXCLUDE.replace("logbook", "knowledge"),
        },
        {"profile.yml": _LISTS + _EXCLUDE, "profiles/lab.yml": "exclude:\n"},
        {"profile.yml": _LISTS + "exclude: {skills: [diagnose]}\n"},
    ],
    ids=[
        "own-list",
        "key-over-a-block",
        "preset",
        "overlay-spells-the-key",
        "only-in-an-overlay",
        "no-such-login",
        "joined",
        "in-a-base",
        "listed-again-over-a-base",
        "overlay-empties-it",
        "another-field",
    ],
)
def test_who_is_shared_is_what_the_build_says(tmp_path: Path, files: dict[str, str]) -> None:
    root = write_files(tmp_path, files)
    step = plan.__globals__
    check = remaining.__globals__
    repo, _texts = step["_read"](root)
    for rel in ("profile.yml", *(rel for rel in files if rel.startswith("profiles/"))):
        overlays = [] if rel == "profile.yml" else [yaml.safe_load(files[rel])]
        built = resolve_profile_document(
            yaml.safe_load(files["profile.yml"]), root / "profile.yml", root_overlays=overlays
        ).raw
        expected = shared_login_names(built)
        merged = step["_merged"](repo, rel)
        assert step["_shared_logins"](merged["config"]) == expected
        layers = [root / "profile.yml", *([root / rel] if overlays else [])]
        assert check["_shared"](check["_build"](layers, root).merged) == expected


@pytest.mark.parametrize(
    ("exclude", "line", "why"),
    [
        ("exclude: [logbook]\n", 4, "an `exclude:` that is no mapping"),
        ("exclude:\n  config: [x]\n", 5, "an `exclude.config` that is no mapping of keys to lists"),
        ("exclude:\n  config:\n    a: b\n", 6, "an `exclude.config.a` that is no list"),
        (
            "exclude:\n  config:\n    modules.web_terminals.enabled: [x]\n",
            6,
            "an `exclude.config.modules.web_terminals.enabled` where "
            "`config.modules.web_terminals.enabled` is no list",
        ),
    ],
)
@pytest.mark.parametrize("rel", ["profile.yml", "profiles/lab.yml", "site/base.yml"])
def test_an_exclusion_the_build_refuses_is_left_and_named_once(
    tmp_path: Path, rel: str, exclude: str, line: int, why: str
) -> None:
    files = {
        "profile.yml": "extends: site/base.yml\n\n\n",
        "site/base.yml": "name: x\n\n\n",
        "profiles/lab.yml": "name: x\n\n\n",
        "tiers/r.yml": "name: r\napps:\n  trim:\n    shown: false\n",
    }
    files[rel] += exclude
    for path in ("profile.yml", "site/base.yml"):
        files[path] += "config:\n" + _ON + "apps:\n  trim:\n"
    root = write_files(tmp_path, files)
    assert plan(root) == {}
    (_app_left, sentence) = remaining(root)
    assert sentence.startswith(f"`{rel}` line {line} has {why}, which the build refuses")
    with pytest.raises(BuildProfileError):
        overlay = yaml.safe_load(files["profiles/lab.yml"])
        resolve_profile_document(
            yaml.safe_load(files["profile.yml"]), root / "profile.yml", root_overlays=[overlay]
        )


def test_an_exclusion_is_not_named_when_no_app_is_left(tmp_path: Path) -> None:
    root = write_files(
        tmp_path, {"profile.yml": _LISTS + "apps:\n  trim:\n", "profiles/lab.yml": _EXCLUDE}
    )
    assert remaining(root) == []
