"""Reconcile each live web-terminal container with the instructions its build carries.

Runs both as the ``osprey up`` post-up hook and standalone via ``osprey users
seed``, sharing one implementation driven directly off the parsed facility
config.

A web-terminal user's instructions are built, not seeded: the shared base text
and that person's own text reach the render's ``CLAUDE.md`` as instruction
pieces at build time. What is left to do in a running container is to hand it
over to its runtime user and to clear what earlier seeds wrote there.

Contract:

* The ``claude-config`` volume is handed to the container's runtime user
  (recursively), and the user-scope ``CLAUDE.md`` there is removed: a launch
  reads project scope only (``--setting-sources project``).
* The context rule ``.claude/rules/web-terminal-context.md`` is removed from
  the project the container's agent runs in, and so is every skill directory
  carrying a ``.deploy-managed`` sentinel under its ``.claude/skills/``. A
  skill directory without the sentinel (the build's own, or one placed by
  hand) is never touched.
* A user whose container isn't up yet is skipped (logged), not fatal — the
  rest of the roster is still reconciled.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from osprey.cli.phase_reporter import report_step as _report_step
from osprey.cli.profile_conventions import CONTEXT_RULE_PATH
from osprey.deployment.compose_generator import resolve_project_name
from osprey.deployment.runtime_helper import get_runtime_command, runtime_env
from osprey.deployment.web_terminals.naming import web_container_name
from osprey.deployment.web_terminals.roster import as_dict, resolve_cards, roster_people
from osprey_connectors.config import ConfigBuilder
from osprey_connectors.logger import get_logger
from osprey_connectors.workspace import BUILD_DIR_NAME

logger = get_logger("deployment.web_terminals.seeding")

#: The rule file earlier seeds wrote each user's context to, relative to the
#: project the agent runs in. The same text is now built into ``CLAUDE.md``, so
#: a copy left in a running container would be read twice.
CONTEXT_RULE_RELPATH = Path(CONTEXT_RULE_PATH)

#: The user-scope file older seeds wrote. Claude Code reads it only with the
#: ``user`` setting source, which no launch turns on; the seed removes it.
_RETIRED_CLAUDE_MD = "/data/claude-config/CLAUDE.md"

#: The sentinel earlier seeds dropped in every skill directory they placed.
_MANAGED_SENTINEL = ".deploy-managed"

# Container-side reconcile. Runs as root (-u 0): the claude-config volume is
# root-owned until its first chown, and only root can chown it to the runtime
# user. $1 = the "uid:gid" owner :func:`_container_seed_owner` queried from the
# container — images name their runtime user differently (osprey, dispatch,
# ...), so ownership is always passed in, never hardcoded. $2 = the retired
# context rule in the project's render zone. $3 = that project's skills
# directory.
#
# The hand-back is RECURSIVE. The volume is the harness's home — `projects/`
# transcripts, `session-env/` hook env files, `sessions/`, caches — and all of
# it must be writable by the runtime user. A volume that outlived an image
# whose entrypoint still ran as root keeps root-owned subtrees a top-level
# chown never reaches: every SessionStart hook then fails with EACCES, no
# transcript is written, and each page load spawns a fresh session.
# Idempotent on an already-owned volume. The transcripts volume nested at
# `projects/` is handed back the same way, on its own line: `chown -R` crosses
# into it anyway, and naming it keeps that from being the only reason it is
# writable. A container without that mount has none to hand back.
_RECONCILE_SH = (
    "set -e\n"
    'owner="$1"\n'
    'chown -R "$owner" /data/claude-config\n'
    '[ ! -d /data/claude-config/projects ] || chown -R "$owner" /data/claude-config/projects\n'
    f"rm -f {_RETIRED_CLAUDE_MD}\n"
    'rm -f "$2"\n'
    '[ -d "$3" ] || exit 0\n'
    'cd "$3"\n'
    "for d in */; do\n"
    '  d="${d%/}"\n'
    f'  if [ -f "$d/{_MANAGED_SENTINEL}" ]; then rm -rf -- "$d"; fi\n'
    "done\n"
)


# Container-side script :func:`_container_seed_owner` runs to learn the uid:gid
# the claude-config volume must be owned by. The image's own OSPREY_RUNTIME_UID
# wins when it is set: it is what the image DECLARES its runtime user to be,
# whereas `id` reports whoever this particular exec happens to run as — which,
# for an image whose entrypoint drops privileges later, is not the same user.
# A bare uid is completed with the current gid, and an unset or EMPTY variable
# falls back to `id` entirely, so images predating the variable keep working
# and an image that exports it empty never yields a ":gid" nobody can chown to.
_OWNER_QUERY_SH = (
    'declared="${OSPREY_RUNTIME_UID:-}"\n'
    'if [ -z "$declared" ]; then\n'
    '  echo "$(id -u):$(id -g)"\n'
    'elif [ "${declared#*:}" = "$declared" ]; then\n'
    '  echo "$declared:$(id -g)"\n'
    "else\n"
    '  echo "$declared"\n'
    "fi\n"
)


def seed_web_terminals(config_path: str | Path, user: str | None = None) -> None:
    """Load ``config_path`` and reconcile one or all live web-terminal users' containers.

    Entry point for ``osprey users seed`` and any other standalone caller.

    Args:
        config_path: Path to the facility ``config.yml``.
        user: If given, reconcile only this user's container. If ``None``
            (default), every user currently on the roster.

    Raises:
        RuntimeError: If every ready container's reconcile failed (see
            :func:`seed_user_containers`).
        ValueError: If ``user`` is given but not present in
            ``modules.web_terminals.users``.
    """
    config = ConfigBuilder(str(config_path), load_env=False).raw_config
    seed_user_containers(config, user=user)


def seed_user_containers(
    config: dict[str, Any],
    *,
    user: str | None = None,
    env: dict[str, str] | None = None,
) -> None:
    """Reconcile one or all live web-terminal containers (see the module contract).

    Callable standalone (env resolved from ``config`` via
    :func:`runtime_helper.runtime_env`) or from the ``osprey up`` post-up hook
    with an already-pinned env, so both paths share one implementation.

    A user whose container isn't up yet is logged and skipped (not fatal);
    the same is true of a single ready container whose reconcile fails, so
    long as at least one *other* ready container in this run succeeds. When
    every container this run attempted fails, that is a systemic
    misconfiguration — e.g. an image whose runtime user cannot be determined
    for the ownership handoff — and is raised. No-op if web terminals are
    disabled or the roster is empty (and ``user`` was not given).

    Each user's targets are derived from their resolved render's
    ``container_project_dir`` (via :func:`renders.resolve_cards`,
    ``strict=True``): the render zone ``<project>/build`` is the project the
    agent runs in.

    Args:
        config: Parsed facility config (a ``ConfigBuilder`` raw-config dict).
        user: If given, reconcile only this user's container; a user not
            present in ``modules.web_terminals.users`` raises rather than
            silently no-op'ing. If ``None`` (default), every user on the roster.
        env: Environment for runtime subprocess calls. Defaults to
            ``runtime_env(config)`` (``os.environ`` pinned with
            ``COMPOSE_PROJECT_NAME``).

    Raises:
        RuntimeError: If at least one container was ready and every ready
            container's reconcile failed.
        ValueError: If ``user`` is given but not present in
            ``modules.web_terminals.users``, or if a roster entry's render
            reference cannot be resolved against
            ``modules.web_terminals.renders`` (see :func:`renders.resolve_cards`).
    """
    modules = as_dict(config.get("modules"))
    web_terminals = as_dict(modules.get("web_terminals"))
    if not web_terminals.get("enabled"):
        return

    # People only: each target is joined to its resolved tier below, and that
    # resolution is the people's.
    roster = roster_people(web_terminals)
    if user is not None:
        targets = [entry for entry in roster if entry["name"] == user]
        if not targets:
            raise ValueError(
                f"User {user!r} is not present in modules.web_terminals.users; nothing was seeded."
            )
    else:
        if not roster:
            return
        targets = roster

    runtime = get_runtime_command(config)[0]
    run_env = env if env is not None else runtime_env(config, ignore_orphans=True)
    project = resolve_project_name(config)
    registry_cfg = as_dict(config.get("registry"))
    # strict=True: an unresolvable render reference is a misconfiguration, not a
    # per-user issue, so it raises here — before any container is touched.
    resolved_by_name = {
        entry["name"]: entry for entry in resolve_cards(web_terminals, registry_cfg, strict=True)
    }

    attempted = 0
    failed = 0
    skipped: list[str] = []
    for entry in targets:
        resolved = resolved_by_name[entry["name"]]
        # Project scope in-container is the RENDER ZONE: the agent is launched
        # against the rendered project under BUILD_DIR_NAME, so that — not the
        # deployment repo root beside it — is the `.claude/` the CLI reads.
        render_zone = f"{resolved['container_project_dir']}/{BUILD_DIR_NAME}"
        outcome = _seed_one_user(runtime, entry["name"], project, render_zone, env=run_env)
        if outcome is None:
            # Container not ready — never counts toward the systemic check, but
            # the count below and the warning after it keep it visible.
            skipped.append(entry["name"])
            continue
        attempted += 1
        if not outcome:
            failed += 1

    # Counts, not an announcement: the per-user lines are DEBUG, so a short
    # seed has to be legible on this line alone.
    _report_step(f"seeded {attempted - failed}/{len(targets)} user containers")
    if skipped:
        logger.warning(
            f"No container was running for web-terminal user(s) {', '.join(skipped)}, "
            "so it was not reconciled. Re-run this once those containers are up."
        )

    if attempted and failed == attempted:
        raise RuntimeError(
            f"Seeding failed for all {attempted} ready web-terminal container(s) — "
            "see the warnings above for each container's error. This looks like a "
            "systemic misconfiguration (e.g. the image is missing something every "
            "seed step depends on), not an isolated per-container issue."
        )


def _seed_one_user(
    runtime: str,
    user: str,
    project: str,
    render_zone: str,
    *,
    env: dict[str, str] | None,
) -> bool | None:
    """Reconcile one user's container; never raise.

    ``project`` is the deployment's compose project, which names the user's
    container (:func:`~osprey.deployment.web_terminals.naming.web_container_name`).
    ``render_zone`` is the in-container project the user's agent runs in.

    Returns:
        ``None`` if the container isn't ready (skipped, doesn't count toward
        the caller's systemic-failure check); ``True`` if the reconcile
        succeeded; ``False`` if the container was ready but it failed.
    """
    container = web_container_name(project, user)
    if not _container_exists(runtime, container, env=env):
        logger.debug(f"  (skipped {user}: container not ready)")
        return None
    try:
        owner = _container_seed_owner(runtime, container, env=env)
        _reconcile(runtime, container, render_zone, owner, env=env)
        logger.debug(f"  seeded {user}")
        return True
    except Exception as exc:
        logger.warning(f"  (skipped {user}: seeding failed: {_describe_seed_error(exc)})")
        return False


def _describe_seed_error(exc: Exception) -> str:
    """Render ``exc`` for the per-user warning, including subprocess stderr when present.

    A bare ``CalledProcessError`` stringifies to just "returned non-zero exit
    status N", which drops the one piece of information (the container's
    stderr) that would tell an operator *why* — critical for diagnosing the
    systemic-failure case in :func:`seed_user_containers`.
    """
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        stderr = stderr.strip()
        if stderr:
            return f"{exc} — stderr: {stderr}"
    return str(exc)


def _container_exists(runtime: str, name: str, *, env: dict[str, str] | None) -> bool:
    """True if a container named ``name`` exists (any state) in the runtime.

    Uses ``<runtime> inspect --type container <name>`` rather than podman-only
    ``container exists``, so the check works identically for both docker and
    podman — either of which :func:`runtime_helper.get_runtime_command` may
    select.
    """
    result = subprocess.run(
        [runtime, "inspect", "--type", "container", name],
        capture_output=True,
        text=True,
        env=env,
    )
    return result.returncode == 0


_OWNER_RE = re.compile(r"^\d+:\d+$")


def _container_seed_owner(runtime: str, container: str, *, env: dict[str, str] | None) -> str:
    """``uid:gid`` of ``container``'s configured runtime user.

    Runs :data:`_OWNER_QUERY_SH` as the container's own default user (no
    ``-u`` override), so the answer is whatever user the image (or a compose
    ``user:`` key) actually starts processes as — the user that must own
    ``/data/claude-config`` for the harness inside to read/write it. The
    image's ``OSPREY_RUNTIME_UID`` wins over ``id`` where it is declared; see
    that script for why. Numeric ``uid:gid`` deliberately, so the follow-up
    ``chown`` works even for a user with no name in the image's
    ``/etc/passwd``.

    Raises:
        RuntimeError: If the container's answer doesn't look like ``uid:gid``
            (e.g. an entrypoint banner polluting stdout) — better to fail this
            user's seed than to chown to garbage.
        subprocess.CalledProcessError: If the exec itself fails.
    """
    result = subprocess.run(
        [runtime, "exec", container, "sh", "-c", _OWNER_QUERY_SH],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    owner = result.stdout.strip()
    if not _OWNER_RE.match(owner):
        raise RuntimeError(
            f"unexpected runtime-owner answer {owner!r} from container {container!r} — "
            "cannot determine the uid:gid to own the seeded files"
        )
    return owner


def _reconcile(
    runtime: str,
    container: str,
    render_zone: str,
    owner: str,
    *,
    env: dict[str, str] | None,
) -> None:
    """Run :data:`_RECONCILE_SH` in ``container`` for the project at ``render_zone``."""
    subprocess.run(
        [
            runtime,
            "exec",
            "-u",
            "0",
            "-i",
            container,
            "sh",
            "-c",
            _RECONCILE_SH,
            "sh",
            owner,
            f"{render_zone}/{CONTEXT_RULE_RELPATH.as_posix()}",
            f"{render_zone}/.claude/skills",
        ],
        check=True,
        env=env,
        capture_output=True,
    )
