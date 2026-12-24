"""``osprey init --revalidate`` deletes the keys of the removed Phoebus bridge.

The build refuses the bridge's keys (the ``phoebus`` section, its server
entry, a server with ``extends: phoebus`` and an ``approval.tools`` policy for
one of its tools). Revalidate deletes every spelling the refusal recognises,
with its own comment, from ``profile.yml``, a tier file and an operator's own
variant overlay, lists what it deleted, and leaves a repo that validates.

The repo is today's demo materialization with the keys put back where a
deployment that ran the bridge wrote them.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.init_cmd import init
from osprey.cli.validate_cmd import validate
from tests._builds import init_project, strip_machine

#: The line the keys follow in profile.yml and tiers/admin.yml.
_PROFILE_ANCHOR = "  web.config_panel.enabled: false\n"
_ADMIN_ANCHOR = "  web.config_panel.enabled: true\n"

_PROFILE_STANZA = (
    "  # The Phoebus bridge on the operator console.\n"
    "  phoebus:\n"
    "    host: 127.0.0.1\n"
    "    port: 7979\n"
    "  claude_code.servers.phoebus.enabled: true\n"
    "  claude_code.servers:\n"
    "    phoebus2:\n"
    "      extends: phoebus\n"
    "      env: {PHOEBUS_BRIDGE_URL: 'http://127.0.0.1:7980'}\n"
)
_ADMIN_STANZA = (
    "  # Admins may drive screens.\n"
    "  phoebus.agent_access: read_write\n"
    "  approval.tools.phoebus_drive: always\n"
)


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One demo materialization to edit copies of, with no machine."""
    root = init_project(tmp_path_factory.mktemp("bridge-keys"), "demo", "demo")
    strip_machine(root)
    return root


def _insert_after(path: Path, anchor: str, text: str) -> None:
    body = path.read_text(encoding="utf-8")
    assert body.count(anchor) == 1, f"{anchor!r} must occur exactly once in {path}"
    path.write_text(body.replace(anchor, anchor + text), encoding="utf-8")


@pytest.fixture
def bridge_repo(materialized: Path, tmp_path: Path) -> Path:
    """The demo repo with the bridge keys in profile.yml, a tier and an overlay."""
    repo = tmp_path / "demo"
    shutil.copytree(materialized, repo)
    _insert_after(repo / "profile.yml", _PROFILE_ANCHOR, _PROFILE_STANZA)
    _insert_after(repo / "tiers" / "admin.yml", _ADMIN_ANCHOR, _ADMIN_STANZA)
    overlay = repo / "profiles" / "night.yml"
    overlay.parent.mkdir(exist_ok=True)
    overlay.write_text(
        "config:\n  web.terminal: false\n  phoebus:\n    require_handle: true\n",
        encoding="utf-8",
    )
    return repo


def _revalidate(repo: Path):
    return CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)


def _spelling_phoebus(repo: Path) -> list[str]:
    return sorted(
        path.relative_to(repo).as_posix()
        for path in repo.rglob("*.yml")
        if ".osprey" not in path.parts and "phoebus" in path.read_text(encoding="utf-8")
    )


def test_the_repo_is_refused_before_the_rewrite(bridge_repo: Path) -> None:
    refused = CliRunner().invoke(validate, ["--repo", str(bridge_repo)])

    assert refused.exit_code != 0
    assert "the Phoebus bridge was removed" in refused.output
    assert "`osprey init --revalidate`" in refused.output


def test_revalidate_deletes_every_key_lists_them_and_then_rests(bridge_repo: Path) -> None:
    first = _revalidate(bridge_repo)

    assert first.exit_code == 0, first.output
    assert _spelling_phoebus(bridge_repo) == []
    output = " ".join(first.output.split())
    assert (
        "profile.yml: `phoebus`, `claude_code.servers.phoebus.enabled`, "
        "`claude_code.servers.phoebus2` deleted: the Phoebus bridge was removed"
    ) in output, first.output
    assert (
        "tiers/admin.yml: `phoebus.agent_access`, `approval.tools.phoebus_drive` "
        "deleted: the Phoebus bridge was removed"
    ) in output, first.output
    assert "profiles/night.yml: `phoebus` deleted" in output, first.output
    profile = (bridge_repo / "profile.yml").read_text(encoding="utf-8")
    admin = (bridge_repo / "tiers" / "admin.yml").read_text(encoding="utf-8")
    # The keys' own comments go with them; the neighbours keep theirs.
    assert "operator console" not in profile
    assert "drive screens" not in admin
    assert _PROFILE_ANCHOR + "  # The raw terminal beside the chat" in profile
    assert _ADMIN_ANCHOR + "  # The raw terminal beside the chat" in admin
    night = yaml.safe_load((bridge_repo / "profiles" / "night.yml").read_text(encoding="utf-8"))
    assert night == {"config": {"web.terminal": False}}

    second = _revalidate(bridge_repo)

    assert second.exit_code == 0, second.output
    assert "already current" in second.output, second.output
    validated = CliRunner().invoke(validate, ["--repo", str(bridge_repo)])
    assert validated.exit_code == 0, validated.output
