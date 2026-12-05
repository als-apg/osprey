"""Seed Claude Code's first-run state so a container's first session starts clean.

Claude Code keeps per-machine application state in ``.claude.json`` — under
``$CLAUDE_CONFIG_DIR`` when that is set, beside ``$HOME`` otherwise. A fresh
container volume holds neither, so the first interactive session walks the
operator through the CLI's own onboarding: a theme picker, security notes, a
terminal-setup offer, then the workspace-trust dialog, and — when the provider
hands Claude Code a raw ``ANTHROPIC_API_KEY`` — an approval prompt for that
key. For a developer on their own machine those are real questions; for an
operator dropped into a deployment OSPREY rendered they are noise at best,
and the trust dialog is a genuine defect: Claude Code applies a project's
``permissions.allow`` rules only after the folder is trusted, so the render's
carefully-built allow list is inert until the operator clicks through a dialog
they have no context to evaluate. Every key this module writes is Claude
Code's own state, which is why it lives in the harness adapter.

The seed is for the interactive terminals and ``osprey chat`` only. An
unattended agent run uses a config dir this module never seeds, so its project
allow rules stay off by design; :func:`is_untrusted_allow_rules_notice` names
the line the CLI prints about it. A web terminal on a host has no entrypoint,
so the server marks its own render trusted at startup
(:func:`seed_workspace_trust`) and nothing else, and ``osprey chat`` does the
same for the render it launches into: the operator still approves every ask,
but without trust the render's allow list is dropped, every read-only tool
reaches the approval card, and a ``--print`` run is refused those reads.

This module writes the state Claude Code would have recorded had the operator
answered, once, from the container entrypoint's root phase — the same phase
that regenerates drifted artifacts and restores scaffold bodies, and for the
same reason: it is a write into state the serving process must find already
in place. Three of the four keys are documented ground
(``projects[<path>].hasTrustDialogAccepted`` is the documented manual-trust
mechanism; ``theme`` never needs seeding because skipping onboarding lands on
Claude Code's default); ``customApiKeyResponses`` is observed app state, so
that one seed is best-effort by design. Which ``<path>`` the CLI reads for a
session in the render is observed too, and :func:`workspace_trust_root` is the
one place that states it.

The contract, asserted in ``tests/agent_runner/test_claude_state.py``:

- **Merge-only**: a key that exists is never rewritten, so a returning
  operator's volume keeps every choice they made.
- **Never clobber**: a file that does not parse is left alone — losing an
  operator's OAuth state would be strictly worse than showing the prompts.
- **Fail open**: like the entrypoint's other maintenance steps, any failure
  is reported and the container still starts, prompts and all.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from osprey.agent_runner.launcher import pinned_cli_version, project_claude_code_config
from osprey_connectors.logger import get_logger
from osprey_connectors.safety_file import atomic_replace
from osprey_connectors.workspace import repo_root_for_config

logger = get_logger("agent_runner.claude_state")

#: Claude Code's per-machine state file, relative to the config dir / HOME.
CLAUDE_STATE_FILENAME = ".claude.json"

#: The provenance file ``osprey build`` stamps into every render; the host trust
#: seed marks only a directory holding it, never an arbitrary working directory.
RENDER_MANIFEST = ".osprey-manifest.json"

#: Each web-terminal user's named volume holding this state is ``<user>`` plus
#: this suffix. Deployed hosts hold volumes under exactly this name, so a
#: different value would give every user an empty volume and detach their
#: existing state.
CLAUDE_CONFIG_VOLUME_SUFFIX = "-claude-config"

#: Each web-terminal user's named volume holding Claude Code's transcripts is
#: ``<user>`` plus this suffix. It mounts at ``<claude-config>/projects``, so the
#: transcripts can be mounted read-only elsewhere without the credentials and
#: session state the claude-config volume holds beside them.
CLAUDE_PROJECTS_VOLUME_SUFFIX = "-claude-projects"

#: A dispatch worker's transcripts volume in shared workspace mode, mounted at
#: ``<agent-data dir>/claude-config/projects``. See
#: :func:`dispatch_claude_projects_volume` for isolated mode.
DISPATCH_CLAUDE_PROJECTS_VOLUME = "dispatch_claude_projects"


def dispatch_claude_projects_volume(index: int | None = None) -> str:
    """The bare compose name of a dispatch worker's transcripts volume.

    ``None`` names the one volume every worker shares in shared workspace mode;
    an index names worker ``index``'s own, beside its ``dispatch_workspace_<index>``.
    """
    if index is None:
        return DISPATCH_CLAUDE_PROJECTS_VOLUME
    return f"{DISPATCH_CLAUDE_PROJECTS_VOLUME}_{index}"


#: The one auth shape whose interactive session prompts for key approval.
#: Token-auth providers (``ANTHROPIC_AUTH_TOKEN``) never see the prompt.
_PROMPTED_AUTH_ENV_VAR = "ANTHROPIC_API_KEY"

#: How Claude Code digests a key into ``customApiKeyResponses``: the trimmed
#: key's last 20 characters. Observed in the pinned CLI, not documented — the
#: reason this particular seed stays best-effort.
_API_KEY_DIGEST_CHARS = 20

#: Claude Code's stderr notice that it left the project's ``permissions.allow``
#: rules off because the state file does not mark the working directory
#: trusted. Observed in the pinned CLI, not documented;
#: ``tests/agent_runner/test_claude_state.py`` runs the pinned CLI to prove it
#: still matches. Only ``settings.json`` is named because the agent launches
#: load the project layer alone, so ``settings.local.json`` never reaches it.
_UNTRUSTED_ALLOW_RULES_NOTICE = re.compile(
    r"Ignoring \d+ permissions\.allow entr(?:y|ies) from \.claude/settings\.json: "
    r"this workspace has not been trusted\."
)


def seed_claude_state(
    render_dir: Path,
    *,
    env: Mapping[str, str] | None = None,
    owner_user: str | None = None,
) -> list[str]:
    """Write the missing first-run keys into Claude Code's state file.

    Args:
        render_dir: The rendered project directory — the cwd every launcher
            starts Claude Code in. Trust is marked on its
            :func:`workspace_trust_root` when that is the render or its
            deployment repo, and on nothing otherwise.
        env: The environment to resolve ``CLAUDE_CONFIG_DIR``/``HOME`` and the
            provider's key from. Defaults to ``os.environ``; injectable for
            tests.
        owner_user: When set and the process runs as root, ``chown`` the state
            file (and the config dir, if this call created it) to this user —
            the entrypoint's privilege-drop target. Root's file in a volume
            the dropped process must rewrite would be worse than no seed.

    Returns:
        Human-readable descriptions of the keys seeded, for the entrypoint
        log. Empty when everything was already in place — or when nothing
        could be done, each case having logged why.
    """
    if env is None:
        env = os.environ

    target = _state_file(env)
    if target is None:
        return []
    base_dir = target.parent
    render_dir = Path(render_dir).resolve()

    state, ok = _load_state(target)
    if not ok:
        return []

    seeded: list[str] = []

    if "hasCompletedOnboarding" not in state:
        state["hasCompletedOnboarding"] = True
        seeded.append("onboarding marked complete")

    cli_version = _pinned_cli_version(render_dir)
    if cli_version and "lastOnboardingVersion" not in state:
        state["lastOnboardingVersion"] = cli_version
        seeded.append(f"onboarding version {cli_version}")

    trust_root = _markable_trust_root(render_dir, state)
    if trust_root is not None:
        entry = state.setdefault("projects", {}).setdefault(str(trust_root), {})
        if "hasTrustDialogAccepted" not in entry:
            entry["hasTrustDialogAccepted"] = True
            seeded.append(f"workspace trust for {trust_root}")

    digest = _api_key_digest(render_dir, env)
    if digest is not None:
        responses = state.setdefault("customApiKeyResponses", {})
        approved = responses.setdefault("approved", [])
        rejected = responses.setdefault("rejected", [])
        if digest not in approved and digest not in rejected:
            approved.append(digest)
            seeded.append("provider API key pre-approved")

    if not seeded:
        return []

    _write_state(target, state)
    _hand_ownership(target, base_dir, owner_user)
    return seeded


def seed_workspace_trust(project_dir: Path, *, env: Mapping[str, str] | None = None) -> bool:
    """Mark the render *project_dir* trusted in Claude Code's state file, and nothing else.

    The host web terminal's half of :func:`seed_claude_state`: a developer's own
    state file keeps its onboarding and key choices, and gains trust for the
    render the server launches Claude Code in. Only a directory holding
    :data:`RENDER_MANIFEST` qualifies, and the entry marked is its
    :func:`workspace_trust_root` when that is the render or its deployment repo,
    and nothing otherwise. A recorded ``false`` for that path is overwritten
    with a warning — the render's allow list is the deployment's decision —
    while every other key and project entry is left as it was. Never clobbers a
    file that does not parse.

    Args:
        project_dir: The render directory the agent CLI runs in.
        env: The environment to resolve ``CLAUDE_CONFIG_DIR``/``HOME`` from.
            Defaults to ``os.environ``.

    Returns:
        ``True`` when the file was written; ``False`` when trust was already in
        place or nothing could be done, the latter having logged why.
    """
    render = Path(project_dir).resolve()
    if not (render / RENDER_MANIFEST).is_file():
        logger.warning("Not marking %s trusted: it holds no %s", render, RENDER_MANIFEST)
        return False
    target = _state_file(env)
    if target is None:
        return False
    state, ok = _load_state(target)
    if not ok:
        return False
    trust_root = _markable_trust_root(render, state)
    if trust_root is None:
        return False
    entry = state.setdefault("projects", {}).setdefault(str(trust_root), {})
    recorded = entry.get("hasTrustDialogAccepted")
    if recorded is True:
        return False
    if recorded is False:
        logger.warning("%s was recorded untrusted in %s; marking it trusted", trust_root, target)
    entry["hasTrustDialogAccepted"] = True
    _write_state(target, state)
    logger.info("Marked %s trusted for Claude Code", trust_root)
    return True


def workspace_trust_root(render_dir: Path) -> Path:
    """The directory Claude Code reads workspace trust from for a session in *render_dir*.

    Claude Code does not look a session up under its working directory. It
    reads ``projects[<path>]`` for the nearest directory at or above the working
    directory that holds a ``.git`` entry of any kind, and for the working
    directory itself only when no such directory exists; a linked worktree is
    read under its main repository instead. Trust recorded for any other path,
    a parent included, does not count. Observed in the pinned CLI, not
    documented; ``tests/agent_runner/test_claude_state.py`` runs the pinned CLI
    over each layout to prove it still holds.

    Args:
        render_dir: The render directory the agent CLI runs in.

    Returns:
        That directory: the render, the deployment repo holding it, or a
        repository enclosing both.
    """
    render = Path(render_dir).resolve()
    repository = next((d for d in (render, *render.parents) if (d / ".git").exists()), None)
    if repository is None:
        return render
    return _main_repository(repository) or repository


def _main_repository(worktree: Path) -> Path | None:
    """The main repository of a linked git worktree; ``None`` for any other directory.

    A linked worktree's ``.git`` is a file naming its git directory, and that
    directory names the main repository's in a ``commondir`` file. A submodule's
    and a ``--separate-git-dir`` repository's git directories hold no such file.
    """
    pointer = worktree / ".git"
    if not pointer.is_file():
        return None
    try:
        text = pointer.read_text(encoding="utf-8", errors="replace").strip()
        if not text.startswith("gitdir:"):
            return None
        git_dir = worktree / text.removeprefix("gitdir:").strip()
        common = (git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except OSError:
        return None
    return common.parent if common.name == ".git" else common


def _markable_trust_root(render: Path, state: dict) -> Path | None:
    """The directory a seed may mark trusted for *render*, if it may mark any.

    ``osprey init`` makes a deployment a git repository, so on a host the
    :func:`workspace_trust_root` is usually the deployment repo, one level above
    the render. That is marked: the deployment is what the operator asked OSPREY
    to run. A repository reaching beyond the deployment is not — a deployment
    kept as a folder of a larger checkout, or in a linked worktree of one, would
    have OSPREY trust a tree it did not render, up to a home directory under
    version control. Such a render gets its allow list only once the operator
    trusts that repository themselves, and until then a warning names it.
    """
    root = workspace_trust_root(render)
    if root in (render, repo_root_for_config(render / "config.yml")):
        return root
    if state.get("projects", {}).get(str(root), {}).get("hasTrustDialogAccepted") is not True:
        logger.warning(
            "Not marking %s trusted: Claude Code reads its trust from the git repository %s, "
            "which holds more than this deployment. The render's allow list stays off until "
            "that repository is trusted in Claude Code, or the deployment is a git repository "
            "of its own.",
            render,
            root,
        )
    return None


def is_untrusted_allow_rules_notice(line: str) -> bool:
    """Tell whether a CLI stderr line is the untrusted allow-rules notice.

    The notice means Claude Code left the project's ``permissions.allow``
    rules off because the working directory is not trusted; the rest of the
    project layer (deny rules, hooks, agents, skills) still loads. A caller
    that keeps those rules off on purpose may drop the line.

    Args:
        line: One stderr line from the Claude Code CLI.

    Returns:
        ``True`` when the line is that notice.
    """
    return _UNTRUSTED_ALLOW_RULES_NOTICE.match(line) is not None


def _state_file(env: Mapping[str, str] | None) -> Path | None:
    """Claude Code's state file under ``CLAUDE_CONFIG_DIR`` or ``HOME``; ``None`` if neither."""
    if env is None:
        env = os.environ
    base = env.get("CLAUDE_CONFIG_DIR", "").strip() or env.get("HOME", "").strip()
    if not base:
        logger.warning(
            "Neither CLAUDE_CONFIG_DIR nor HOME is set; cannot locate Claude Code's "
            "state file, so the first session will show the interactive setup prompts."
        )
        return None
    return Path(base) / CLAUDE_STATE_FILENAME


#: Read only by Claude Code under the same account: it holds account state and API-key digests.
_STATE_FILE_MODE = 0o600


def _write_state(target: Path, state: dict) -> None:
    """Replace the state file whole, creating its directory if needed."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Replaced whole: a torn write would trip Claude Code's corrupt-config
    # recovery on the very first launch this seed exists to smooth. Owner-only,
    # because it holds account state and approved API-key digests.
    atomic_replace(
        target,
        (json.dumps(state, indent=2) + "\n").encode("utf-8"),
        mode=_STATE_FILE_MODE,
        sync="best_effort",
    )


def _load_state(target: Path) -> tuple[dict, bool]:
    """Read the existing state file. ``(state, ok)``; ``ok=False`` means abort.

    Missing file → empty state, proceed. Unparseable or non-object content →
    abort without touching the file: this seed must never be the reason an
    operator's OAuth session or MCP registrations are lost.
    """
    if not target.is_file():
        return {}, True
    try:
        state = json.loads(target.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(
            "Existing %s could not be parsed (%s); leaving it untouched — the "
            "first session may show the interactive setup prompts.",
            target,
            exc,
        )
        return {}, False
    if not isinstance(state, dict):
        logger.warning("Existing %s is not a JSON object; leaving it untouched.", target)
        return {}, False
    return state, True


def _pinned_cli_version(render_dir: Path) -> str | None:
    """The render's ``claude_code.cli_version`` pin, if it states one."""
    try:
        return pinned_cli_version(project_claude_code_config(render_dir))
    except Exception as exc:  # a version is nice-to-have, never blocking
        logger.warning("Could not read cli_version from %s (%r)", render_dir / "config.yml", exc)
        return None


def _api_key_digest(render_dir: Path, env: Mapping[str, str]) -> str | None:
    """The approval digest for the provider's key, when the prompt would fire.

    Only a resolved provider whose auth reaches Claude Code as
    ``ANTHROPIC_API_KEY`` triggers the interactive approval prompt, and only
    when the container actually carries a key value. Everything here fails
    open to ``None``: no provider, no resolvable config, no key — no seed.
    """
    config_path = render_dir / "config.yml"
    if not config_path.is_file():
        return None
    try:
        import yaml

        from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

        config = yaml.safe_load(config_path.read_text()) or {}
        spec = ClaudeCodeModelResolver.resolve(
            config.get("claude_code") or {},
            (config.get("api") or {}).get("providers") or {},
            include_telemetry=False,
        )
    except Exception as exc:  # the other seeds must still land
        logger.warning("Could not resolve the provider spec from %s (%r)", config_path, exc)
        return None
    if spec is None or spec.auth_env_var != _PROMPTED_AUTH_ENV_VAR:
        return None
    key = env.get(spec.auth_secret_env or _PROMPTED_AUTH_ENV_VAR, "").strip()
    if not key:
        return None
    return key[-_API_KEY_DIGEST_CHARS:]


def _hand_ownership(target: Path, base_dir: Path, owner_user: str | None) -> None:
    """Chown the seed's writes to the privilege-drop target, when root wrote them.

    Mirrors the entrypoint's state-zone hand-back: any root-phase step that
    writes where the dropped process must later write hands its files over
    before the drop. The directory is handed over too (non-recursively, like
    the CLAUDE.md seeder's chown of the same mount): Claude Code rewrites the
    state file through a tmp + rename, and a rename needs write on the
    DIRECTORY — a fresh named volume mounts root-owned, so an osprey-owned
    file in a root-owned directory would still be one Claude Code cannot
    update. A no-op when unprivileged (tests, ``--user`` starts) or when no
    owner was named.
    """
    if not owner_user or os.name != "posix" or os.geteuid() != 0:
        return
    try:
        import pwd

        record = pwd.getpwnam(owner_user)
        os.chown(target, record.pw_uid, record.pw_gid)
        os.chown(base_dir, record.pw_uid, record.pw_gid)
    except (KeyError, OSError) as exc:
        logger.warning(
            "Could not hand %s to user %r (%s); the session may be unable to update it.",
            target,
            owner_user,
            exc,
        )
