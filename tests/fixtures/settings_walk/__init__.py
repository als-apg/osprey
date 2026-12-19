"""The owner-walk fixture deployment for the settings-changes flow.

One real build of the ``demo`` preset, with the ``change-proposals`` service
declared (``change_proposals: {}``) or, in the second variant, not. Three login
renders are copied out of it: the regular login ``alice`` (her access level's
render), the admin ``carol`` and the shared login ``logbook``. The deployment's
repository files at build time are kept as the base branch the test fake forge
holds, so the service reads the same values the renders were built from.

Both the in-process harness (:mod:`tests.fixtures.settings_walk.harness`) and
the browser launcher (:mod:`tests.fixtures.settings_walk.serve`) start from
:func:`build_walk`. A finished build is reused: the walk file under the
destination names it, so a launcher pointed at a test session's build serves
that build instead of building again.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "ADMIN",
    "INERT_RULE",
    "INERT_RULE_TEXT",
    "LOGINS",
    "PERMISSION_ROW",
    "REGULAR",
    "SHARED",
    "SWITCHABLE_CHECK",
    "Walk",
    "build_walk",
    "walk_rows",
]

#: The regular login: a person on the roster, with a tray and no admin rights.
REGULAR: Final = "alice"
#: The admin login: it accepts, declines and prepares.
ADMIN: Final = "carol"
#: The shared login: one card everyone on the roster may open.
SHARED: Final = "logbook"
#: Every login of the walk, in the order the launcher starts them.
LOGINS: Final = (REGULAR, SHARED, ADMIN)

#: The Permissions row the regular login opens with and the walk stages first:
#: an approval choice that is ``skip`` today, so ``always`` is one native choice.
PERMISSION_ROW: Final = "approval.tools.channel_read"
#: A check the page shows as switchable: off today, and a login may ask for it on.
SWITCHABLE_CHECK: Final = "code_review.enabled"

#: The preset the walk deployment is initialised from, and its project name.
_PRESET: Final = "demo"
#: The render each login's terminal serves, inside the build directory.
_RENDERS: Final = {REGULAR: "demo-readwrite", ADMIN: "demo-admin", SHARED: "demo-logbook"}
#: What declares the change-proposals service in a profile.
_SERVICE_ENTRY: Final = "\nchange_proposals: {}\n"
#: A text of the deployment's own that only the walk holds: a script tag, an
#: event handler and a raw HTML block, which the page must render inert. It is
#: written into the walk's repository before the build, so it never reaches
#: the instruction text the presets are pinned to.
INERT_RULE: Final = "walk-inert-markup"
INERT_RULE_TEXT: Final = (
    "---\n"
    "description: A deployment text holding a script tag and raw HTML\n"
    "---\n\n"
    "# Walk inert markup\n\n"
    "Read every value back after a write.\n\n"
    "<script>window.__walkScriptRan = true;</script>\n\n"
    '<img src="walk-missing.png" onerror="window.__walkHandlerRan = true">\n\n'
    '<div class="walk-raw-block" onclick="window.__walkHandlerRan = true">A raw block.</div>\n'
)
#: The file under a walk directory naming a finished build.
_WALK_FILE: Final = "walk.json"
#: The repository directories the fake forge does not hold.
_NOT_IN_REPO: Final = frozenset({"build", "var", ".git", ".venv", "node_modules", "__pycache__"})
#: The repository files the fake forge holds, by suffix.
_REPO_SUFFIXES: Final = frozenset({".yml", ".yaml", ".json", ".md"})


@dataclass(frozen=True)
class Walk:
    """One built walk deployment.

    Attributes:
        root: The walk directory: the renders and the repository snapshot.
        service: Whether the deployment declares the change-proposals service.
        renders: The render each login's terminal serves, by login.
        repository: The deployment's repository files at build time, by path:
            the base branch the fake forge holds.
    """

    root: Path
    service: bool
    renders: dict[str, Path]
    repository: dict[str, str]

    def render(self, login: str) -> Path:
        return self.renders[login]


@contextmanager
def _build_env() -> Iterator[None]:
    saved = os.environ.get("OSPREY_CANOPY_PAYLOAD_CHECK")
    os.environ["OSPREY_CANOPY_PAYLOAD_CHECK"] = "0"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("OSPREY_CANOPY_PAYLOAD_CHECK", None)
        else:
            os.environ["OSPREY_CANOPY_PAYLOAD_CHECK"] = saved


def _snapshot(repo: Path) -> dict[str, str]:
    """The repository's text files a settings change can land in, by relative path."""
    files: dict[str, str] = {}
    for path in sorted(repo.rglob("*")):
        relative = path.relative_to(repo)
        if relative.parts[0] in _NOT_IN_REPO or not path.is_file():
            continue
        if path.suffix in _REPO_SUFFIXES:
            files[relative.as_posix()] = path.read_text(encoding="utf-8")
    return files


def _copy_render(render: Path, destination: Path) -> Path:
    """Copy one login render, leaving out the image context it holds."""
    shutil.copytree(render, destination, ignore=shutil.ignore_patterns(".image"), symlinks=True)
    return destination


def _load(root: Path) -> Walk:
    named = json.loads((root / _WALK_FILE).read_text(encoding="utf-8"))
    return Walk(
        root=root,
        service=named["service"],
        renders={login: root / "renders" / login for login in LOGINS},
        repository=json.loads((root / "repository.json").read_text(encoding="utf-8")),
    )


def build_walk(root: Path, *, service: bool = True) -> Walk:
    """Build the walk deployment under ``root``, or reuse the one built there.

    Args:
        root: The walk directory; created when absent.
        service: Whether the profile declares the change-proposals service.

    Returns:
        The walk deployment. Its source repository is deleted once the renders
        and the repository snapshot are copied out.
    """
    from tests._builds import init_project, run_build

    root = Path(root)
    if (root / _WALK_FILE).is_file():
        walk = _load(root)
        if walk.service is not service:
            raise ValueError(f"{root} holds a walk built with service={walk.service}")
        return walk
    root.mkdir(parents=True, exist_ok=True)
    builds = root / "repo"
    shutil.rmtree(builds, ignore_errors=True)
    builds.mkdir()
    repo = init_project(builds, _PRESET, _PRESET)
    rules = repo / "agent" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    (rules / f"{INERT_RULE}.md").write_text(INERT_RULE_TEXT, encoding="utf-8")
    if service:
        profile = repo / "profile.yml"
        profile.write_text(profile.read_text(encoding="utf-8") + _SERVICE_ENTRY, encoding="utf-8")
    with _build_env():
        result = run_build(repo)
    if result.exit_code != 0:
        raise RuntimeError(f"the walk deployment did not build:\n{result.output}")
    repository = _snapshot(repo)
    renders = root / "renders"
    shutil.rmtree(renders, ignore_errors=True)
    for login, name in _RENDERS.items():
        render = _copy_render(repo / "build" / name, renders / login)
        # A render with no repo above it is its own repo root, as in a
        # container: a terminal's start-up re-sync reads the deployment's own
        # texts from there, so each render keeps the repo's copy of them.
        shutil.copytree(repo / "agent", render / "agent")
    (root / "repository.json").write_text(json.dumps(repository), encoding="utf-8")
    shutil.rmtree(builds)
    (root / _WALK_FILE).write_text(json.dumps({"service": service}), encoding="utf-8")
    return _load(root)


def _changes(node: object) -> Iterator[dict]:
    if isinstance(node, dict):
        change = node.get("change")
        if isinstance(change, dict):
            yield change
        for child in node.values():
            yield from _changes(child)
    elif isinstance(node, list):
        for child in node:
            yield from _changes(child)


def walk_rows(walk: Walk) -> dict[str, dict]:
    """The two rows the walk opens on, as the regular login's page shows them.

    Raises:
        AssertionError: The regular login's Permissions section offers no
            native choice on :data:`PERMISSION_ROW`, or its Checks section does
            not show :data:`SWITCHABLE_CHECK` as a switch the login may ask to
            change. The walk would then open on something other than what the
            owner rules on.

    Returns:
        ``{"permission": ..., "check": ...}``: each row's change object.
    """
    from osprey.interfaces.web_terminal.settings_page import payload
    from osprey.interfaces.web_terminal.settings_page.render_reader import read_render

    facts = read_render(walk.render(REGULAR))
    environ = dict(os.environ)
    sections = {
        "permission": (payload.permissions(facts, login=REGULAR, environ=environ), PERMISSION_ROW),
        "check": (payload.checks(facts, login=REGULAR, environ=environ), SWITCHABLE_CHECK),
    }
    rows: dict[str, dict] = {}
    for name, (section, handle) in sections.items():
        found = [change for change in _changes(section) if change.get("handle") == handle]
        assert found, f"the regular login's page shows no {handle} row"
        rows[name] = found[0]
    permission, check = rows["permission"], rows["check"]
    assert permission["may_propose"] is True, permission
    assert permission["current"] in permission["values"] and len(permission["values"]) > 1
    assert check["may_propose"] is True and check["type"] == "bool", check
    return rows
