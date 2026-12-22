"""``osprey init --revalidate`` carries tier ``apps:`` and boolean app keys to root lines.

The repo under test is the frozen pre-migration fixture
``fixtures/revalidate_apps_before/``: ``six_logins`` as it stood before app lines
moved to the root, with four applications, tier ``apps:`` entries and a variant
overlay (``profiles/lab.yml``) carrying ``apps:``. The fixture is never migrated in
the tree; each test migrates a copy.

The expected selection tables below are literals captured once from the
pre-migration loader (``osprey.apps.loader.check_deployment`` on origin/main, run
on this fixture), never computed by the step's own reader. Each row is
``(shown, panel_hidden, access)`` with ``access`` the expanded wire value; an
application a render does not show is ``(False, False, None)``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.apps.loader import ROOT_LOGIN, check_deployment
from osprey.cli.init_revalidate import revalidate_repo

FIXTURE = Path(__file__).parent / "fixtures" / "revalidate_apps_before"

BOB_CAROL = '["user:bob","user:carol"]'

#: The pre-migration loader's selection with no variant, by login (tier file, or
#: ``profile.yml`` for the host render).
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


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "six-logins"
    shutil.copytree(FIXTURE, root)
    return root


@pytest.fixture
def migrated(repo: Path) -> tuple[Path, Any]:
    return repo, revalidate_repo(repo)


def _select(root: Path, variant: str | None) -> dict[str, dict[str, tuple[bool, bool, Any]]]:
    """Every old login's selection, read through the new loader."""
    setting = root / ".env.variant"
    if variant is None:
        setting.unlink(missing_ok=True)
    else:
        setting.write_text(f"OSPREY_PROFILE_VARIANT={variant}\n", encoding="utf-8")
    apps = check_deployment(root)
    renders = {ROOT_LOGIN: ROOT_LOGIN}
    for card, tier in CARD_TIER.items():
        render = apps.card_render[card]
        assert renders.setdefault(tier, render) == render, f"tier {tier!r} split"
    table = {}
    for login, render in renders.items():
        table[login] = {
            app: (True, bool(s.panel_hidden), s.access) if s.shown else (False, False, None)
            for app, s in sorted(apps.selections[render].apps.items())
        }
    return table


def _texts(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted(root.rglob("*.yml"))
    }


@pytest.mark.parametrize(("variant", "expected"), [(None, BEFORE), ("lab", BEFORE_LAB)])
def test_the_migrated_repo_selects_what_every_render_selected_before(
    migrated: tuple[Path, Any], variant: str | None, expected: dict
) -> None:
    root, _result = migrated
    assert _select(root, variant) == expected


def test_no_tier_file_keeps_an_apps_block(migrated: tuple[Path, Any]) -> None:
    root, _result = migrated
    for path in sorted((root / "tiers").glob("*.yml")):
        assert "apps" not in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}), path.name


def _line(root: Path, rel: str, app: str) -> dict[str, Any]:
    data = yaml.safe_load((root / rel).read_text(encoding="utf-8"))
    return data["apps"][app]


def test_root_shown_true_keeps_the_host_and_root_false_drops_it(
    migrated: tuple[Path, Any],
) -> None:
    root, _result = migrated
    beta = _line(root, "profile.yml", "beta-like")
    gamma = _line(root, "profile.yml", "gamma-like")
    assert "host" in beta["shown"]
    assert "host" not in gamma["shown"]
    # A shared login is selected by its card name, never by `tier:`.
    assert {"controls", "knowledge", "logbook"} <= set(beta["shown"])
    assert not any(m in beta["shown"] for m in ("tier:controls", "tier:logbook"))
    # The root list access the shared logins inherited is keyed by their names.
    assert beta["access"]["controls"] == ["tier:admin", "user:bob"]
    assert beta["access"]["logbook"] == ["tier:admin", "user:bob", "user:carol"]


def test_a_tier_relying_on_the_add_default_is_shown_by_an_explicit_line(
    migrated: tuple[Path, Any],
) -> None:
    root, _result = migrated
    line = _line(root, "profile.yml", "controls-admin-like")
    assert line["shown"] == ["host", "roster", "controls"]
    assert line["services"]["controls-admin"]["network"] == "host"


def test_an_absent_line_keeps_its_panel_hidden_key(migrated: tuple[Path, Any]) -> None:
    root, _result = migrated
    line = _line(root, "profile.yml", "delta-like")
    assert "shown" not in line
    assert line["panel_hidden"] == {"host": True, "roster": True}


def test_the_overlay_line_is_complete(migrated: tuple[Path, Any]) -> None:
    root, result = migrated
    line = _line(root, "profiles/lab.yml", "gamma-like")
    assert line["shown"] == ["tier:readwrite", "logbook"]
    assert line["access"] == {
        "roster": ["user:alice"],
        "logbook": ["user:alice", "user:carol"],
    }
    assert any(a.startswith("profiles/lab.yml: apps.gamma-like carried") for a in result.applied)


def test_comments_around_the_lines_are_kept(migrated: tuple[Path, Any]) -> None:
    root, _result = migrated
    text = (root / "profile.yml").read_text(encoding="utf-8")
    assert "# every render" in text
    assert text.index("# Hidden on the root") < text.index("  gamma-like:")
    assert text.index("# Hidden on the root") > text.index("  beta-like:")


def test_a_bare_root_entry_keeps_its_comment(repo: Path) -> None:
    """``gamma-like:`` with no value still has its comment above its carried line."""
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert text.count("  gamma-like:\n    shown: false\n") == 1
    profile.write_text(
        text.replace("  gamma-like:\n    shown: false\n", "  gamma-like:\n"), encoding="utf-8"
    )

    result = revalidate_repo(repo)

    assert any(a.startswith("profile.yml: apps.gamma-like carried") for a in result.applied)
    text = profile.read_text(encoding="utf-8")
    comment = text.index("  # Hidden on the root; one tier and one shared login show it.\n")
    assert text.index("  beta-like:") < comment < text.index("  gamma-like:\n    shown:")
    assert text.index("# No `shown` anywhere") > text.index("  gamma-like:")


@pytest.mark.parametrize(
    "mounts",
    [
        "          - {source: /tmp/a, target: /a}\n",
        "          - {source: /tmp/a, target: /a}\n          # note\n"
        "          - {source: /tmp/b, target: /b}\n",
    ],
    ids=["one-item", "comment-between-items"],
)
def test_a_line_carried_after_a_list_of_flow_mappings_stays_in_its_entry(
    repo: Path, mounts: str
) -> None:
    """The entry's last node is a block list of ``{...}`` items, then the next entry's comment."""
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    env = "        env: [CONTROLS_ADMIN_EXTRA]\n"
    assert text.count(env) == 1
    profile.write_text(text.replace(env, "        mounts:\n" + mounts), encoding="utf-8")

    revalidate_repo(repo)

    text = profile.read_text(encoding="utf-8")
    assert mounts + "    shown: [host, roster, controls]\n  # Shown everywhere," in text, text


def test_the_last_entry_keeps_its_line_above_the_next_top_level_comment(repo: Path) -> None:
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    last = "  delta-like:\n    panel_hidden: true\n\nconfig:\n"
    assert text.count(last) == 1
    mounts = "        mounts:\n          - {source: /tmp/a, target: /a}\n"
    profile.write_text(
        text.replace(
            last,
            "  delta-like:\n    services:\n      delta:\n"
            + mounts
            + "# ── The configuration ──\n# Read by every render.\nconfig:\n",
        ),
        encoding="utf-8",
    )
    readonly = repo / "tiers" / "readonly.yml"
    readonly.write_text(
        readonly.read_text(encoding="utf-8") + "  delta-like:\n    panel_hidden: true\n",
        encoding="utf-8",
    )

    revalidate_repo(repo)

    text = profile.read_text(encoding="utf-8")
    assert mounts + "    panel_hidden:\n" in text, text
    assert text.index("# ── The configuration ──") > text.index("    panel_hidden:\n")
    assert text.index("# ── The configuration ──") < text.index("config:\n")


def test_each_carried_entry_is_reported(migrated: tuple[Path, Any]) -> None:
    _root, result = migrated
    for app in ("beta-like", "controls-admin-like", "delta-like", "gamma-like"):
        assert any(a.startswith(f"profile.yml: apps.{app} carried") for a in result.applied), app
    for tier in ("controls", "logbook", "readonly", "readwrite"):
        assert f"tiers/{tier}.yml: `apps:` removed" in " | ".join(result.applied)


def test_an_entry_that_cannot_be_carried_is_reported(repo: Path) -> None:
    (repo / "tiers" / "readonly.yml").write_text(
        (repo / "tiers" / "readonly.yml").read_text(encoding="utf-8")
        + "  unknown-app:\n    shown: true\n",
        encoding="utf-8",
    )
    result = revalidate_repo(repo)
    assert any("apps.unknown-app" in step for step in result.manual_steps)


def test_a_second_run_changes_nothing(migrated: tuple[Path, Any]) -> None:
    root, _result = migrated
    first = _texts(root)
    again = revalidate_repo(root)
    assert _texts(root) == first
    assert not [a for a in again.applied if "apps" in a]
