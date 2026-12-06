"""Seeding Claude Code's first-run state for containerized deployments.

A fresh container volume is, from Claude Code's point of view, a brand-new
machine: the interactive CLI walks the operator through onboarding (theme
picker, security notes, terminal setup), asks whether to trust the project
folder, and — under a raw-key provider — whether to use the ambient API key.
None of that is an operator's decision in a deployment OSPREY rendered: the
render already states the theme, the permissions, and the provider. Worse, the
trust dialog is not cosmetic: the rendered ``permissions.allow`` list does not
apply until the folder is trusted, so an unseeded first session runs with a
degraded permission surface.

:func:`osprey.agent_runner.claude_state.seed_claude_state` writes the state
Claude Code would have recorded had the operator answered, into the
``.claude.json`` the container's ``CLAUDE_CONFIG_DIR``/``HOME`` names. The
properties asserted here:

- **Merge-only.** A key that exists is never rewritten — a returning
  operator's live volume keeps every choice they made, including an explicit
  ``hasCompletedOnboarding: false``.
- **Never clobber.** A file that does not parse is left byte-for-byte alone;
  losing an operator's OAuth state to a seed step would be strictly worse
  than showing the prompts.
- **The trust key is the one Claude Code reads.** Trust is recorded against
  the directory the CLI looks a session in the render up under: the render
  itself, or the deployment repository when that is a git repository. A
  repository reaching beyond the deployment is never marked.
- **Provider-conditional key approval.** Only a provider whose auth reaches
  Claude Code as ``ANTHROPIC_API_KEY`` triggers the CLI's key-approval
  prompt, so only that shape is seeded; token-auth proxies get nothing.
- **Idempotent.** A second run against its own output writes nothing.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path

import pytest

from osprey.agent_runner.claude_state import (
    CLAUDE_CONFIG_VOLUME_SUFFIX,
    CLAUDE_STATE_FILENAME,
    RENDER_MANIFEST,
    is_untrusted_allow_rules_notice,
    seed_claude_state,
    seed_workspace_trust,
    workspace_trust_root,
)

# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def render_dir(tmp_path: Path) -> Path:
    """A minimal render: a directory holding a config.yml with a pinned CLI."""
    render = tmp_path / "build"
    render.mkdir()
    (render / "config.yml").write_text(
        "claude_code:\n  provider: anthropic\n  cli_version: '2.1.239'\n"
    )
    (render / RENDER_MANIFEST).write_text("{}")
    return render


@pytest.fixture()
def config_dir(tmp_path: Path) -> Path:
    """The volume-backed directory ``CLAUDE_CONFIG_DIR`` points at."""
    d = tmp_path / "claude-config"
    d.mkdir()
    return d


def _seed(render: Path, config_dir: Path, **env: str) -> list[str]:
    return seed_claude_state(render, env={"CLAUDE_CONFIG_DIR": str(config_dir), **env})


def _state(config_dir: Path) -> dict:
    return json.loads((config_dir / CLAUDE_STATE_FILENAME).read_text())


# ── fresh volume ─────────────────────────────────────────────────────────────


def test_fresh_volume_gets_onboarding_trust_and_version(render_dir, config_dir):
    seeded = _seed(render_dir, config_dir)

    state = _state(config_dir)
    assert state["hasCompletedOnboarding"] is True
    assert state["lastOnboardingVersion"] == "2.1.239"
    assert state["projects"][str(render_dir)]["hasTrustDialogAccepted"] is True
    assert seeded  # every action is reported for the entrypoint log


def test_the_seeded_state_file_is_owner_only_whatever_the_umask(render_dir, config_dir):
    """It holds account state and approved key digests that no other uid reads."""
    previous = os.umask(0o022)
    try:
        _seed(render_dir, config_dir)
    finally:
        os.umask(previous)

    assert (config_dir / CLAUDE_STATE_FILENAME).stat().st_mode & 0o777 == 0o600


def test_config_dir_is_created_when_missing(render_dir, tmp_path):
    """A named volume mounts as an existing dir, but a bare HOME may not hold one."""
    config_dir = tmp_path / "not-yet"
    seed_claude_state(render_dir, env={"CLAUDE_CONFIG_DIR": str(config_dir)})
    assert (config_dir / CLAUDE_STATE_FILENAME).is_file()


def test_home_fallback_when_config_dir_unset(render_dir, tmp_path):
    """The single-user image sets HOME only; state lands at ~/.claude.json."""
    home = tmp_path / "home"
    home.mkdir()
    seed_claude_state(render_dir, env={"HOME": str(home)})
    assert (home / CLAUDE_STATE_FILENAME).is_file()


def test_the_entrypoint_call_reads_the_process_environment(render_dir, config_dir, monkeypatch):
    """The entrypoint passes no env: both lookups fall back to ``os.environ``."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    assert seed_claude_state(render_dir)
    assert _state(config_dir)["projects"][str(render_dir)]["hasTrustDialogAccepted"] is True


def test_no_target_dir_is_a_reported_noop(render_dir):
    """Neither CLAUDE_CONFIG_DIR nor HOME: nowhere to write, and no crash."""
    assert seed_claude_state(render_dir, env={}) == []


# ── merge-only semantics ─────────────────────────────────────────────────────


def test_existing_keys_and_unrelated_state_survive(render_dir, config_dir):
    """The seed adds what is missing and rewrites nothing that exists."""
    (config_dir / CLAUDE_STATE_FILENAME).write_text(
        json.dumps(
            {
                "hasCompletedOnboarding": False,  # an explicit choice, kept
                "oauthAccount": {"email": "op@example.org"},  # untouched
                "projects": {
                    "/somewhere/else": {"hasTrustDialogAccepted": False},
                },
            }
        )
    )

    _seed(render_dir, config_dir)

    state = _state(config_dir)
    assert state["hasCompletedOnboarding"] is False
    assert state["oauthAccount"] == {"email": "op@example.org"}
    assert state["projects"]["/somewhere/else"] == {"hasTrustDialogAccepted": False}
    # ...while the render's own trust entry is still added beside it.
    assert state["projects"][str(render_dir)]["hasTrustDialogAccepted"] is True


def test_existing_project_entry_gains_only_the_missing_key(render_dir, config_dir):
    (config_dir / CLAUDE_STATE_FILENAME).write_text(
        json.dumps({"projects": {str(render_dir): {"exampleFiles": ["a.py"]}}})
    )

    _seed(render_dir, config_dir)

    entry = _state(config_dir)["projects"][str(render_dir)]
    assert entry["exampleFiles"] == ["a.py"]
    assert entry["hasTrustDialogAccepted"] is True


def test_corrupt_state_file_is_left_untouched(render_dir, config_dir):
    """A parse failure must not cost the operator their file."""
    corrupt = '{"oauthAccount": '  # truncated write
    (config_dir / CLAUDE_STATE_FILENAME).write_text(corrupt)

    assert _seed(render_dir, config_dir) == []
    assert (config_dir / CLAUDE_STATE_FILENAME).read_text() == corrupt


def test_second_run_is_a_silent_noop(render_dir, config_dir):
    _seed(render_dir, config_dir)
    before = (config_dir / CLAUDE_STATE_FILENAME).read_text()

    assert _seed(render_dir, config_dir) == []
    assert (config_dir / CLAUDE_STATE_FILENAME).read_text() == before


# ── provider-conditional API-key approval ────────────────────────────────────


def test_anthropic_key_is_pre_approved_by_its_last_20_chars(render_dir, config_dir):
    key = "sk-ant-api03-" + "x" * 40
    _seed(render_dir, config_dir, ANTHROPIC_API_KEY=key)

    approved = _state(config_dir)["customApiKeyResponses"]["approved"]
    assert approved == [key[-20:]]


def test_token_auth_provider_seeds_no_key_approval(config_dir, tmp_path):
    """A proxy provider authenticates with ANTHROPIC_AUTH_TOKEN — no prompt exists."""
    render = tmp_path / "build"
    render.mkdir()
    (render / "config.yml").write_text(
        "claude_code:\n"
        "  provider: cborg\n"
        "api:\n"
        "  providers:\n"
        "    cborg:\n"
        "      default_model: claude-haiku-4-5\n"
        "      models: [claude-haiku-4-5]\n"
    )

    _seed(render, config_dir, CBORG_API_KEY="cborg-secret", ANTHROPIC_AUTH_TOKEN="cborg-secret")

    assert "customApiKeyResponses" not in _state(config_dir)


def test_missing_key_value_seeds_no_approval(render_dir, config_dir):
    """Provider says ANTHROPIC_API_KEY but the container got no key: nothing to approve."""
    _seed(render_dir, config_dir)
    assert "customApiKeyResponses" not in _state(config_dir)


def test_already_rejected_digest_is_respected(render_dir, config_dir):
    key = "sk-ant-api03-" + "y" * 40
    (config_dir / CLAUDE_STATE_FILENAME).write_text(
        json.dumps({"customApiKeyResponses": {"approved": [], "rejected": [key[-20:]]}})
    )

    _seed(render_dir, config_dir, ANTHROPIC_API_KEY=key)

    responses = _state(config_dir)["customApiKeyResponses"]
    assert responses["approved"] == []
    assert responses["rejected"] == [key[-20:]]


# ── degraded configs ─────────────────────────────────────────────────────────


def test_render_without_config_still_seeds_onboarding_and_trust(config_dir, tmp_path):
    """No config.yml: no version, no provider — the universal keys still land."""
    render = tmp_path / "bare"
    render.mkdir()

    _seed(render, config_dir)

    state = _state(config_dir)
    assert state["hasCompletedOnboarding"] is True
    assert "lastOnboardingVersion" not in state
    assert state["projects"][str(render)]["hasTrustDialogAccepted"] is True


# ── host web terminal: workspace trust only ─────────────────────────────────


def test_host_trust_marks_only_the_render_and_keeps_every_other_key(render_dir, config_dir):
    """A developer's own state file gains one key; nothing else is seeded or rewritten."""
    before = {
        "hasCompletedOnboarding": False,
        "oauthAccount": {"email": "dev@example.org"},
        "projects": {"/somewhere/else": {"hasTrustDialogAccepted": False}},
    }
    (config_dir / CLAUDE_STATE_FILENAME).write_text(json.dumps(before))

    assert seed_workspace_trust(render_dir, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is True

    state = _state(config_dir)
    assert state.pop("projects") == {
        "/somewhere/else": {"hasTrustDialogAccepted": False},
        str(render_dir): {"hasTrustDialogAccepted": True},
    }
    before.pop("projects")
    assert state == before
    assert (config_dir / CLAUDE_STATE_FILENAME).stat().st_mode & 0o777 == 0o600


def test_host_trust_overrides_a_recorded_false_for_the_render(render_dir, config_dir):
    (config_dir / CLAUDE_STATE_FILENAME).write_text(
        json.dumps({"projects": {str(render_dir): {"hasTrustDialogAccepted": False, "x": 1}}})
    )

    assert seed_workspace_trust(render_dir, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is True

    assert _state(config_dir)["projects"][str(render_dir)] == {
        "hasTrustDialogAccepted": True,
        "x": 1,
    }


def test_host_trust_already_in_place_writes_nothing(render_dir, config_dir):
    state_file = config_dir / CLAUDE_STATE_FILENAME
    state_file.write_text(
        json.dumps({"projects": {str(render_dir): {"hasTrustDialogAccepted": True}}})
    )
    before = state_file.stat().st_mtime_ns

    assert seed_workspace_trust(render_dir, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is False
    assert state_file.stat().st_mtime_ns == before


def test_host_trust_falls_back_to_home_and_leaves_a_corrupt_file_alone(render_dir, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    assert seed_workspace_trust(render_dir, env={"HOME": str(home)}) is True
    assert json.loads((home / CLAUDE_STATE_FILENAME).read_text()) == {
        "projects": {str(render_dir): {"hasTrustDialogAccepted": True}}
    }

    corrupt = '{"oauthAccount": '
    (home / CLAUDE_STATE_FILENAME).write_text(corrupt)
    assert seed_workspace_trust(render_dir, env={"HOME": str(home)}) is False
    assert (home / CLAUDE_STATE_FILENAME).read_text() == corrupt


def test_host_trust_refuses_a_directory_that_is_not_a_render(tmp_path, config_dir):
    """Only a directory `osprey build` produced is trusted, never an arbitrary cwd."""
    stray = tmp_path / "not-a-render"
    stray.mkdir()

    assert seed_workspace_trust(stray, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is False
    assert not (config_dir / CLAUDE_STATE_FILENAME).exists()


def test_host_trust_warns_when_it_overrides_a_recorded_false(render_dir, config_dir, caplog):
    (config_dir / CLAUDE_STATE_FILENAME).write_text(
        json.dumps({"projects": {str(render_dir): {"hasTrustDialogAccepted": False}}})
    )

    with caplog.at_level(logging.WARNING):
        assert seed_workspace_trust(render_dir, env={"CLAUDE_CONFIG_DIR": str(config_dir)})

    assert any("recorded untrusted" in r.getMessage() for r in caplog.records)


# ── which directory carries the trust ────────────────────────────────────────


def _deployment(tmp_path: Path) -> tuple[Path, Path]:
    """A deployment repo with its render one level down: ``(repo, render)``."""
    repo = tmp_path / "deployment"
    render = repo / "build"
    render.mkdir(parents=True)
    (render / RENDER_MANIFEST).write_text("{}")
    return repo, render


def _trusted(config_dir: Path) -> list[str]:
    projects = _state(config_dir).get("projects", {})
    return [path for path, entry in projects.items() if entry.get("hasTrustDialogAccepted")]


def test_a_render_outside_any_repository_is_its_own_trust_root(tmp_path):
    _, render = _deployment(tmp_path)

    assert workspace_trust_root(render) == render


def test_a_deployment_that_is_a_repository_is_the_trust_root(tmp_path):
    """``osprey init`` makes the deployment a git repository, and the CLI keys trust on it."""
    repo, render = _deployment(tmp_path)
    (repo / ".git").mkdir()

    assert workspace_trust_root(render) == repo


def test_a_deployment_checked_out_as_a_submodule_is_the_trust_root(tmp_path):
    repo, render = _deployment(tmp_path)
    module = tmp_path / ".git" / "modules" / "deployment"
    module.mkdir(parents=True)
    (repo / ".git").write_text(f"gitdir: {module}\n")

    assert workspace_trust_root(render) == repo


def test_a_git_entry_inside_the_render_keeps_the_render_the_trust_root(tmp_path):
    repo, render = _deployment(tmp_path)
    (repo / ".git").mkdir()
    (render / ".git").mkdir()

    assert workspace_trust_root(render) == render


def test_a_repository_enclosing_the_deployment_is_the_trust_root(tmp_path):
    (tmp_path / ".git").mkdir()
    _, render = _deployment(tmp_path)

    assert workspace_trust_root(render) == tmp_path


def test_a_linked_worktree_has_its_main_repository_for_trust_root(tmp_path):
    repo, render = _deployment(tmp_path)
    git_dir = tmp_path / "main" / ".git" / "worktrees" / "deployment"
    git_dir.mkdir(parents=True)
    (git_dir / "commondir").write_text("../..\n")
    (repo / ".git").write_text(f"gitdir: {git_dir}\n")

    assert workspace_trust_root(render) == tmp_path / "main"


def test_host_trust_marks_the_deployment_repository_and_not_the_render(tmp_path, config_dir):
    repo, render = _deployment(tmp_path)
    (repo / ".git").mkdir()

    assert seed_workspace_trust(render, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is True

    assert _state(config_dir) == {"projects": {str(repo): {"hasTrustDialogAccepted": True}}}


def test_host_trust_never_marks_a_repository_enclosing_the_deployment(tmp_path, config_dir, caplog):
    """A deployment kept as a folder of a larger checkout: that checkout is not ours to trust."""
    (tmp_path / ".git").mkdir()
    _, render = _deployment(tmp_path)

    with caplog.at_level(logging.WARNING):
        assert seed_workspace_trust(render, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is False

    assert not (config_dir / CLAUDE_STATE_FILENAME).exists()
    assert any(f"repository {tmp_path}," in r.getMessage() for r in caplog.records)


def test_host_trust_says_nothing_once_the_operator_trusts_the_enclosing_repository(
    tmp_path, config_dir, caplog
):
    (tmp_path / ".git").mkdir()
    _, render = _deployment(tmp_path)
    state_file = config_dir / CLAUDE_STATE_FILENAME
    state_file.write_text(
        json.dumps({"projects": {str(tmp_path): {"hasTrustDialogAccepted": True}}})
    )
    before = state_file.read_text()

    with caplog.at_level(logging.WARNING):
        assert seed_workspace_trust(render, env={"CLAUDE_CONFIG_DIR": str(config_dir)}) is False

    assert state_file.read_text() == before
    assert caplog.records == []


def test_first_run_seed_marks_the_deployment_repository(tmp_path, config_dir):
    repo, render = _deployment(tmp_path)
    (repo / ".git").mkdir()

    _seed(render, config_dir)

    assert _trusted(config_dir) == [str(repo)]


def test_first_run_seed_keeps_its_other_keys_when_no_directory_can_be_trusted(tmp_path, config_dir):
    (tmp_path / ".git").mkdir()
    _, render = _deployment(tmp_path)

    seeded = _seed(render, config_dir)

    assert seeded == ["onboarding marked complete"]
    assert _state(config_dir) == {"hasCompletedOnboarding": True}


# ── the per-user volume that holds this state ────────────────────────────────

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUFFIX_OWNER = _REPO_ROOT / "src" / "osprey" / "agent_runner" / "claude_state.py"


def test_claude_config_volume_suffix_is_the_deployed_spelling():
    """Deployed hosts hold each user's state volume under exactly this name, so
    this literal changes only alongside a migration of those volumes, never on
    its own."""
    assert CLAUDE_CONFIG_VOLUME_SUFFIX == "-claude-config"


def _docstring_constants(tree: ast.AST) -> set[int]:
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }


def test_no_other_module_spells_the_volume_suffix():
    """Every producer of a per-user state-volume name reads the one constant.

    Python sources are scanned for string constants (f-string parts included),
    docstrings excepted; templates are scanned line by line with Jinja comments
    and ``#`` comment lines removed, since prose may name the volume.
    """
    offenders: list[str] = []
    for root in (_REPO_ROOT / "src", _REPO_ROOT / "packages"):
        for path in sorted(root.rglob("*.py")):
            if path == _SUFFIX_OWNER:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docstrings = _docstring_constants(tree)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings
                    and "-claude-config" in node.value
                ):
                    offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}")
    for path in sorted((_REPO_ROOT / "src" / "osprey" / "templates").rglob("*.j2")):
        text = re.sub(
            r"\{#.*?#\}",
            lambda m: "\n" * m.group(0).count("\n"),
            path.read_text(encoding="utf-8"),
            flags=re.S,
        )
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip().startswith("#") and "-claude-config" in line:
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}")
    assert offenders == []


# ── the untrusted allow-rules notice ─────────────────────────────────────────

_SAMPLE_RENDER = "/var/osprey/build"
_SAMPLE_CONFIG_DIR = "/var/osprey/agent_data/claude-config"


def _notice(count: str) -> str:
    """The CLI's untrusted-workspace notice, verbatim from the pinned CLI."""
    return (
        f"Ignoring {count} from .claude/settings.json: this workspace has not been "
        "trusted. Run Claude Code interactively here once and accept the trust dialog, or set "
        f'projects["{_SAMPLE_RENDER}"].hasTrustDialogAccepted: true in '
        f"{_SAMPLE_CONFIG_DIR}/.claude.json."
    )


@pytest.mark.parametrize("count", ["1 permissions.allow entry", "4 permissions.allow entries"])
def test_the_notice_is_recognised_in_both_numbers(count: str) -> None:
    assert is_untrusted_allow_rules_notice(_notice(count))


@pytest.mark.parametrize(
    "line",
    [
        _notice("1 permissions.additionalDirectories entry"),
        "error: " + _notice("1 permissions.allow entry"),
        "Warning: no stdin data received in 3s, proceeding without it. If piping from a slow "
        "command, redirect stdin explicitly: < /dev/null to skip, or wait longer.",
        "",
    ],
)
def test_other_stderr_lines_are_not_the_notice(line: str) -> None:
    assert not is_untrusted_allow_rules_notice(line)


@pytest.mark.usefixtures("real_agent_cli")
def test_the_pinned_cli_prints_the_notice_in_the_recognised_form(tmp_path: Path) -> None:
    """The pinned CLI's notice still matches the recognised form.

    The notice is observed in the pinned CLI, not documented, so this runs the
    real binary — the installed ``claude`` a headless run is pointed at: a CLI
    bump that rewords it must fail here instead of letting the notice back
    into dispatch run records. Never skips.
    """
    from osprey.agent_runner.errors import AgentCliUnavailableError
    from osprey.agent_runner.launcher import agent_cli_path
    from osprey.cli.templates.scaffolding import _DEFAULT_CLAUDE_CLI_VERSION

    try:
        binary = agent_cli_path({"cli_version": _DEFAULT_CLAUDE_CLI_VERSION})
    except AgentCliUnavailableError as exc:
        pytest.fail(f"this check needs the pinned Claude Code and must not skip:\n{exc}")

    render = tmp_path / "render"
    (render / ".claude").mkdir(parents=True)
    (render / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"allow": ["Read(/data/**)"], "deny": ["WebFetch"]}})
    )
    config = tmp_path / "config"
    config.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "CLAUDE_CONFIG_DIR": str(config),
        "ANTHROPIC_API_KEY": "sk-test",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }

    proc = subprocess.Popen(
        [str(binary), "-p", "hi", "--max-turns", "1", "--setting-sources=project"],
        cwd=render,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    timer = threading.Timer(30, proc.kill)
    timer.start()
    seen: list[str] = []
    notice: str | None = None
    try:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.rstrip()
            seen.append(line)
            if line.startswith("Ignoring "):
                notice = line
                break
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()

    assert notice is not None, "the CLI printed no notice:\n" + "\n".join(seen)
    assert is_untrusted_allow_rules_notice(notice), notice
    assert "1 permissions.allow entry" in notice
    assert not any("deny" in line for line in seen)

    state_file = config / CLAUDE_STATE_FILENAME
    if state_file.exists():
        projects = json.loads(state_file.read_text()).get("projects", {})
        assert not any(entry.get("hasTrustDialogAccepted") for entry in projects.values())


# ── the directory the pinned CLI reads trust from ────────────────────────────


def _pinned_cli() -> Path:
    """The pinned Claude Code binary; a host without it fails the test, never skips it."""
    from osprey.agent_runner.errors import AgentCliUnavailableError
    from osprey.agent_runner.launcher import agent_cli_path
    from osprey.cli.templates.scaffolding import _DEFAULT_CLAUDE_CLI_VERSION

    try:
        return Path(agent_cli_path({"cli_version": _DEFAULT_CLAUDE_CLI_VERSION}))
    except AgentCliUnavailableError as exc:
        pytest.fail(f"this check needs the pinned Claude Code and must not skip:\n{exc}")


def _allow_rules_notice_of_a_session_in(render: Path, config: Path, home: Path) -> str | None:
    """Start the pinned CLI headless in *render* and return its untrusted notice, if any.

    The CLI settles which settings apply before it reports the session started,
    so the run is ended at its first line of output and the notice, when there
    is one, is already on stderr. No model is reached.
    """
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "CLAUDE_CONFIG_DIR": str(config),
        "ANTHROPIC_API_KEY": "sk-test",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    proc = subprocess.Popen(
        [
            str(_pinned_cli()),
            "-p",
            "hi",
            "--max-turns",
            "1",
            "--setting-sources=project",
            "--output-format=stream-json",
            "--verbose",
        ],
        cwd=render,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    timer = threading.Timer(60, proc.kill)
    timer.start()
    try:
        assert proc.stdout is not None
        started = proc.stdout.readline()
    finally:
        timer.cancel()
        proc.kill()
    _, stderr = proc.communicate()
    assert '"subtype":"init"' in started, f"the CLI never started a session:\n{stderr}"
    notices = [line for line in stderr.splitlines() if is_untrusted_allow_rules_notice(line)]
    return notices[0] if notices else None


def _git(*args: str, cwd: Path) -> None:
    identity = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
    }
    subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, env={**os.environ, **identity}
    )


def _plain_folder(deployment: Path) -> None:
    deployment.mkdir(parents=True)


def _own_repository(deployment: Path) -> None:
    deployment.mkdir(parents=True)
    _git("init", "--quiet", cwd=deployment)


def _submodule_checkout(deployment: Path) -> None:
    deployment.parent.mkdir(parents=True)
    _git("init", "--quiet", cwd=deployment.parent)
    module = deployment.parent / ".git" / "modules" / deployment.name
    module.parent.mkdir()
    _git("init", "--quiet", f"--separate-git-dir={module}", str(deployment), cwd=deployment.parent)


def _folder_of_a_larger_repository(deployment: Path) -> None:
    deployment.mkdir(parents=True)
    _git("init", "--quiet", cwd=deployment.parent)


def _linked_worktree(deployment: Path) -> None:
    main = deployment.parent / "main"
    main.mkdir(parents=True)
    _git("init", "--quiet", cwd=main)
    _git("commit", "--quiet", "--allow-empty", "-m", "first", cwd=main)
    _git("worktree", "add", "--quiet", str(deployment), cwd=main)


def _session_render(tmp_path: Path, layout) -> tuple[Path, Path, Path]:
    """A render with one allow rule under *layout*: ``(render, config dir, home)``."""
    deployment = (tmp_path / "checkout" / "deployment").resolve()
    layout(deployment)
    render = deployment / "build"
    (render / ".claude").mkdir(parents=True)
    (render / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"allow": ["Read(/data/**)"]}})
    )
    (render / RENDER_MANIFEST).write_text("{}")
    config = tmp_path / "config"
    config.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    return render, config, home


@pytest.mark.usefixtures("real_agent_cli")
@pytest.mark.parametrize("layout", [_plain_folder, _own_repository, _submodule_checkout])
def test_the_pinned_cli_applies_the_allow_list_of_a_seeded_render(tmp_path: Path, layout) -> None:
    """The seed marks the directory the pinned CLI reads trust from.

    Which directory that is depends on the git layout around the render and is
    observed, not documented, so this runs the real binary for each layout a
    deployment is trusted in: a CLI bump that keys trust differently must fail
    here instead of sending every allowed tool to the approval card.
    """
    render, config, home = _session_render(tmp_path, layout)

    assert seed_workspace_trust(render, env={"CLAUDE_CONFIG_DIR": str(config)}) is True

    assert _allow_rules_notice_of_a_session_in(render, config, home) is None


@pytest.mark.usefixtures("real_agent_cli")
@pytest.mark.parametrize("layout", [_folder_of_a_larger_repository, _linked_worktree])
def test_the_pinned_cli_reads_trust_from_outside_a_deployment_the_seed_refuses(
    tmp_path: Path, layout
) -> None:
    """Where the seed marks nothing, the CLI does look outside the deployment.

    The other half of the observation above: were the CLI to key these layouts
    on the deployment after all, the seed would be refusing a directory it
    could mark, and the deployment's allow list would be off for no reason.
    """
    render, config, home = _session_render(tmp_path, layout)

    assert seed_workspace_trust(render, env={"CLAUDE_CONFIG_DIR": str(config)}) is False

    notice = _allow_rules_notice_of_a_session_in(render, config, home)
    assert notice is not None
    named = re.search(r'projects\["(.+?)"\]', notice)
    assert named is not None, notice
    assert Path(named.group(1)) == workspace_trust_root(render)
    assert not workspace_trust_root(render).is_relative_to(render.parent)
