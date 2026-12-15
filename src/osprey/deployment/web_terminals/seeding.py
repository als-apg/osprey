"""Seed per-user context and skills into web-terminal containers.

Runs both as the ``osprey up`` post-up hook and standalone via ``osprey users
seed``, sharing one implementation driven directly off the parsed facility
config. Reads the on-disk ``build/docker/web-terminal-context/`` overlay tree
the build renders (:func:`_context_dir`) and reconciles each live user
container.

Contract:

* The user's context is REPLACED every run: the overlay tree's ``base.md``
  concatenated with the user's ``extra.md`` (or the legacy flat ``<user>.md``),
  written to ``.claude/rules/web-terminal-context.md`` in the project the
  container's agent runs in. That is project scope, the only scope a launch
  loads (``--setting-sources project``); the user scope under
  ``$CLAUDE_CONFIG_DIR`` is never read, so a ``CLAUDE.md`` there reaches no
  session. A user whose resolved render sets ``seed_base: false`` is seeded
  from its ``extra.md`` alone, with no base prepend — the shared base is
  opt-out per render (default on). An empty context writes no file.
* ``skills/`` is idempotent and non-destructive via a ``.deploy-managed``
  sentinel dropped inside the container: only sentinel-bearing skill dirs are
  ever touched. A skill dir that arrived some other way (hand-placed under
  ``skills/``, no sentinel) always survives a reseed. Every overlay-shipped
  skill dir gets
  re-stamped; a previously-managed skill the overlay no longer ships is
  removed.
* A user whose container isn't up yet is skipped (logged), not fatal — the
  rest of the roster is still seeded.
* The overlay tree's ``base.md`` is required whenever at least one
  to-be-seeded user's render keeps the base prepend (``seed_base: true``, the
  default); its absence then aborts the whole seed up front (a misconfiguration,
  not a per-user issue) — mirroring the bash source's ``exit 1``. When every
  seeded user opts out (``seed_base: false``), a missing base.md is not an error.
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any

from osprey.cli.phase_reporter import report_step as _report_step
from osprey.cli.profile_conventions import CONTEXT_RULE_PATH
from osprey.deployment.compose_generator import resolve_project_name, resolve_repo_root
from osprey.deployment.runtime_helper import get_runtime_command, runtime_env
from osprey.deployment.web_terminals.naming import web_container_name
from osprey.deployment.web_terminals.roster import as_dict, resolve_cards, roster_people
from osprey_connectors.config import ConfigBuilder
from osprey_connectors.logger import get_logger
from osprey_connectors.workspace import BUILD_DIR_NAME

logger = get_logger("deployment.web_terminals.seeding")

# Overlay tree root, relative to the RENDERED PROJECT — i.e. to `build/` in a
# deployment repo, not to the repo root and not to the source-zone
# `agent/context/` a profile authors. The tree is build output: every
# `osprey build` installs the framework's fallback base.md here
# (templates/manager.py), lets a profile's own `agent/context/base.md`
# replace it, and copies each roster user's authored directory in below it
# (profile_conventions.py's `web-terminal-context` convention, whose
# destination is this same project-relative path). Seeding reads what the build
# produced, so it resolves against the same zone.
_CONTEXT_RELPATH = Path("docker/web-terminal-context")

#: Where a user's context lands, relative to the project the agent runs in.
#: A rule file without ``paths:`` frontmatter is part of the project's
#: instructions in every session, and project scope is what every launch loads.
CONTEXT_RULE_RELPATH = Path(CONTEXT_RULE_PATH)

#: The user-scope file older seeds wrote. Claude Code reads it only with the
#: ``user`` setting source, which no launch turns on; the seed removes it.
_RETIRED_CLAUDE_MD = "/data/claude-config/CLAUDE.md"

# Container-side script the concatenated context is piped into. Runs as root
# (-u 0): the claude-config volume is root-owned until its first chown, and
# only root can chown it to the runtime user. $1 = the "uid:gid" owner
# :func:`_container_seed_owner` queried from the container — images name their
# runtime user differently (osprey, dispatch, ...), so ownership is always
# passed in, never hardcoded. $2 = the context file in the project's render
# zone, which is root-owned like the seeded skills beside it: a file the
# runtime user could rewrite would let one session edit the instructions the
# next one starts from.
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
_CONTEXT_SH = (
    "set -e\n"
    'owner="$1"\n'
    'chown -R "$owner" /data/claude-config\n'
    '[ ! -d /data/claude-config/projects ] || chown -R "$owner" /data/claude-config/projects\n'
    f"rm -f {_RETIRED_CLAUDE_MD}\n"
    'target="$2"\n'
    'mkdir -p "$(dirname "$target")"\n'
    'cat > "$target"\n'
    'chown 0:0 "$target"\n'
    'chmod 0644 "$target"\n'
    '[ -s "$target" ] || rm -f "$target"\n'
)

# Container-side script the skills tar stream is piped into. Implements the
# three-phase skill reconcile (see module docstring):
#   1. drop deploy-managed dirs this overlay no longer ships
#   2. drop + re-extract every currently-shipped skill (so edits/removed files
#      inside an already-managed skill land too)
#   3. re-stamp .deploy-managed on each
# $1 = space-separated skill names this overlay currently ships (possibly
# empty); $2 = the target project_skills_dir; $3 = the container's runtime
# "uid:gid" (see _CONTEXT_SH), passed for call-shape parity with the
# context seed but deliberately NOT used as the owner here: the render zone
# this target now lives in is root-owned, so the reconcile chowns to 0:0. A
# render-zone file the runtime user can rewrite would let a session edit the
# skills the next session loads.
_SKILLS_RECONCILE_SH = (
    "set -e\n"
    'target="$2"\n'
    'mkdir -p "$target"\n'
    'cd "$target"\n'
    'names="$1"\n'
    "for d in */; do\n"
    '  d="${d%/}"\n'
    '  [ -f "$d/.deploy-managed" ] || continue\n'
    "  keep=0\n"
    "  for name in $names; do\n"
    '    [ "$name" = "$d" ] && keep=1 && break\n'
    "  done\n"
    '  [ "$keep" -eq 0 ] && rm -rf -- "$d"\n'
    "done\n"
    "for name in $names; do\n"
    '  rm -rf -- "$name"\n'
    "done\n"
    "tar -xf -\n"
    "for name in $names; do\n"
    '  [ -d "$name" ] && touch "$name/.deploy-managed"\n'
    "done\n"
    'chown -R 0:0 "$target"\n'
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


def _context_dir(config: dict[str, Any], config_path: str | Path | None = None) -> Path:
    """Absolute path to this deployment's rendered web-terminal context overlay.

    Derived from the deployment repo by construction rather than from the
    working directory. ``osprey up`` chdirs to the repo root, but the
    overlay tree is one zone down in ``build/``, so a cwd-relative
    ``docker/web-terminal-context`` names a directory a deployment repo simply
    does not have. Resolved there, a seed either aborts on a ``base.md`` it
    reports missing from a path that never existed, or — for a roster whose
    renders all opt out of the base prepend — reports every user seeded while
    their containers receive nothing, since an absent per-user ``extra.md`` and
    an empty ``skills/`` are both legitimate.
    """
    return Path(resolve_repo_root(config, config_path)) / BUILD_DIR_NAME / _CONTEXT_RELPATH


def seed_web_terminals(config_path: str | Path, user: str | None = None) -> None:
    """Load ``config_path`` and (re)seed one or all live web-terminal users' containers.

    Entry point for ``osprey users seed`` and any other standalone caller.

    Args:
        config_path: Path to the facility ``config.yml``.
        user: If given, seed only this user's container. If ``None`` (default),
            seed every user currently on the roster.

    Raises:
        RuntimeError: If the overlay tree's ``base.md`` is missing while
            some to-be-seeded user's render keeps ``seed_base`` (the default),
            or if every ready container's seed failed (see
            :func:`seed_user_containers`).
        ValueError: If ``user`` is given but not present in
            ``modules.web_terminals.users``.
    """
    config = ConfigBuilder(str(config_path)).raw_config
    seed_user_containers(config, user=user, config_path=config_path)


def seed_user_containers(
    config: dict[str, Any],
    *,
    user: str | None = None,
    env: dict[str, str] | None = None,
    config_path: str | Path | None = None,
) -> None:
    """(Re)seed the context and skills into one or all live web-terminal containers.

    Callable standalone (env resolved from ``config`` via
    :func:`runtime_helper.runtime_env`) or from the ``osprey up`` post-up hook
    with an already-pinned env, so both paths share one implementation of the
    container-side reconcile contract.

    A user whose container isn't up yet is logged and skipped (not fatal —
    seeding continues for the rest of the roster); the same is true of a
    single ready container whose seed fails, so long as at least one *other*
    ready container in this run succeeds. But when every container this run
    actually attempted (i.e. every container that existed and was execed into)
    fails, that is treated as a systemic misconfiguration — e.g. an image
    whose runtime user cannot be determined for the ownership handoff — rather
    than an isolated per-user issue, and raised so ``osprey up``/``osprey users seed``
    surfaces it instead of silently reporting success with nothing seeded.

    A missing ``base.md`` is a misconfiguration too, and not a per-user
    problem, so it aborts before any user is touched — but only when at least
    one to-be-seeded user's render keeps the base prepend (``seed_base: true``,
    the default). When every seeded user opts out (``seed_base: false``), each
    is seeded from its ``extra.md`` alone and a missing base.md is tolerated.
    No-op if web terminals are disabled or the roster is empty (and ``user``
    was not given).

    Each user's targets are derived from their resolved render's
    ``container_project_dir`` (via :func:`renders.resolve_cards`,
    ``strict=True``), so every user's context and skills land in their own
    render's project's render zone (``<project>/build/.claude/rules/`` and
    ``<project>/build/.claude/skills/``, the ``.claude/`` the CLI actually
    reads at project scope). The ``base.md``/``extra.md`` overlay convention is
    the same for every user regardless of render.

    Args:
        config: Parsed facility config (a ``ConfigBuilder``
            raw-config dict).
        user: If given, seed only this user's container; a user not present in
            ``modules.web_terminals.users`` raises rather than silently
            no-op'ing. If ``None`` (default), seed every user on the roster.
        env: Environment for runtime subprocess calls. Defaults to
            ``runtime_env(config)`` (``os.environ`` pinned with
            ``COMPOSE_PROJECT_NAME``).
        config_path: Path the ``config`` was loaded from, when the caller has
            it. Only used to locate the overlay tree (see :func:`_context_dir`),
            and only as the most authoritative of the several ways
            :func:`~osprey.deployment.compose_generator.resolve_repo_root` can
            answer that — omitting it falls back to the config's own
            ``project_root``, then to the working directory, exactly as every
            other deploy-path caller does.

    Raises:
        RuntimeError: If the overlay tree's ``base.md`` is missing while
            some to-be-seeded user's render keeps ``seed_base`` (the default),
            or if at least one container was ready and every ready container's
            seed failed.
        ValueError: If ``user`` is given but not present in
            ``modules.web_terminals.users``, or if a roster entry's render
            reference cannot be resolved against
            ``modules.web_terminals.renders`` (see
            :func:`renders.resolve_cards`).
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
    # per-user issue, so it raises here — before any container is touched — same
    # as the base.md check below.
    resolved_by_name = {
        entry["name"]: entry for entry in resolve_cards(web_terminals, registry_cfg, strict=True)
    }

    # base.md is required only when at least one to-be-seeded user's render
    # keeps the base prepend (seed_base=True, the default). If every seeded user
    # opts out (seed_base=False), the seed uses each user's extra.md alone and a
    # missing base.md is not an error. This resolves after render resolution so
    # the requirement follows the actual roster — but still before any container
    # is touched, keeping the missing-base.md abort a pre-flight misconfiguration
    # rather than a per-user failure.
    context_dir = _context_dir(config, config_path)
    base_md_path = context_dir / "base.md"
    base_md_exists = base_md_path.is_file()
    needs_base = any(resolved_by_name[entry["name"]]["seed_base"] for entry in targets)
    if needs_base and not base_md_exists:
        raise RuntimeError(
            f"{base_md_path} not found — cannot seed the web-terminal context. Every seeded "
            "web-terminal user whose render keeps seed_base (the default) "
            "requires a base.md context file."
        )
    base_content = base_md_path.read_text(encoding="utf-8") if base_md_exists else ""

    attempted = 0
    failed = 0
    skipped: list[str] = []
    for entry in targets:
        resolved = resolved_by_name[entry["name"]]
        # Project scope, not $CLAUDE_CONFIG_DIR — the launcher runs the CLI with
        # --setting-sources project, which makes everything under
        # $CLAUDE_CONFIG_DIR inert. Project scope in-container is the RENDER
        # ZONE: the agent is launched against the rendered project under
        # BUILD_DIR_NAME, so that — not the deployment repo root beside it — is
        # the `.claude/` the CLI reads.
        render_zone = f"{resolved['container_project_dir']}/{BUILD_DIR_NAME}"
        outcome = _seed_one_user(
            runtime,
            entry["name"],
            project,
            base_content,
            render_zone,
            context_dir,
            seed_base=resolved["seed_base"],
            env=run_env,
        )
        if outcome is None:
            # Container not ready — never counts toward the systemic check, but
            # the count below and the warning after it keep it visible.
            skipped.append(entry["name"])
            continue
        attempted += 1
        if not outcome:
            failed += 1

    # Counts, not an announcement: the per-user lines are DEBUG now, so a short
    # seed has to be legible on this line alone.
    _report_step(f"seeded {attempted - failed}/{len(targets)} user contexts")
    if skipped:
        logger.warning(
            f"No container was running for web-terminal user(s) {', '.join(skipped)}, "
            "so their context was not seeded. Re-run this once those containers "
            "are up, or those users start with no web-terminal context and no skills."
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
    base_content: str,
    render_zone: str,
    context_dir: Path,
    *,
    seed_base: bool = True,
    env: dict[str, str] | None,
) -> bool | None:
    """Seed one user's container; never raise.

    ``project_name`` is the deployment's compose project, which names the
    user's container (:func:`~osprey.deployment.web_terminals.naming.web_container_name`).
    ``render_zone`` is the in-container project the user's agent runs in; the
    context and the skills land in its ``.claude/``. ``context_dir`` is the
    resolved overlay root (:func:`_context_dir`) this user's ``extra.md`` and
    ``skills/`` are read from.

    ``seed_base`` (default ``True``) controls whether ``base_content`` is
    prepended ahead of the user's ``extra.md``. When ``False``, the user's
    context is its ``extra.md`` alone — the per-render base opt-out. With
    ``seed_base=True`` the payload is the byte-for-byte
    ``base_content + extra_content`` concatenation.

    Returns:
        ``None`` if the container isn't ready (skipped, doesn't count toward
        the caller's systemic-failure check); ``True`` if the seed succeeded;
        ``False`` if the container was ready but the seed failed.
    """
    container = web_container_name(project, user)
    if not _container_exists(runtime, container, env=env):
        logger.debug(f"  (skipped {user}: container not ready)")
        return None
    try:
        owner = _container_seed_owner(runtime, container, env=env)
        extra_content = _resolve_extra_md(user, context_dir)
        payload = base_content + extra_content if seed_base else extra_content
        context_target = f"{render_zone}/{CONTEXT_RULE_RELPATH.as_posix()}"
        _seed_context(runtime, container, payload, context_target, owner, env=env)
        skills_src = context_dir / user / "skills"
        skills_target = f"{render_zone}/.claude/skills"
        _seed_skills(runtime, container, skills_src, skills_target, owner, env=env)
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


def _resolve_extra_md(user: str, context_dir: Path) -> str:
    """The per-user ``extra.md`` content, or ``""`` if neither path exists.

    Per-user overlay lives at ``<context_dir>/<user>/extra.md``; falls back to
    the legacy flat ``<context_dir>/<user>.md`` for facilities that haven't
    migrated to the directory layout yet. Matches the bash source's
    ``cat base.md "$extra_md" 2>/dev/null``: a missing extra file is not an
    error, it just contributes no content.
    """
    extra_md = context_dir / user / "extra.md"
    legacy_md = context_dir / f"{user}.md"
    if not extra_md.is_file() and legacy_md.is_file():
        extra_md = legacy_md
    if extra_md.is_file():
        return extra_md.read_text(encoding="utf-8")
    return ""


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


def _seed_context(
    runtime: str,
    container: str,
    payload: str,
    target: str,
    owner: str,
    *,
    env: dict[str, str] | None,
) -> None:
    """Pipe ``payload`` into ``target`` in ``container``, and hand the config volume to ``owner``."""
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
            _CONTEXT_SH,
            "sh",
            owner,
            target,
        ],
        input=payload.encode("utf-8"),
        check=True,
        env=env,
        capture_output=True,
    )


def _seed_skills(
    runtime: str,
    container: str,
    skills_src: Path,
    project_skills_dir: str,
    owner: str,
    *,
    env: dict[str, str] | None,
) -> None:
    """Tar ``skills_src`` and reconcile it into ``project_skills_dir`` inside ``container``.

    Tars an empty stream when ``skills_src`` doesn't exist, so the
    container-side reconcile still runs and cleans up any previously-managed
    skill dirs even after the overlay's ``skills/`` disappears entirely.
    """
    names = (
        sorted(p.name for p in skills_src.iterdir() if p.is_dir()) if skills_src.is_dir() else []
    )
    tar_bytes = _build_skills_tar(skills_src)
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
            _SKILLS_RECONCILE_SH,
            "sh",
            " ".join(names),
            project_skills_dir,
            owner,
        ],
        input=tar_bytes,
        check=True,
        env=env,
        capture_output=True,
    )


def _build_skills_tar(skills_src: Path) -> bytes:
    """Tar the contents of ``skills_src`` (entries relative to it), excluding ``.DS_Store``.

    Mirrors ``tar -C "$skills_src" -cf - --exclude=.DS_Store .``: entries land
    at ``<skill_name>/...`` inside the archive, not ``<skills_src>/<skill_name>/...``.
    An empty/missing ``skills_src`` produces a valid, empty tar stream.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        if skills_src.is_dir():
            # Sort by path parts (not the path string) so a directory always
            # sorts before its own children regardless of naming, which tar
            # extraction order requires.
            for path in sorted(
                skills_src.rglob("*"), key=lambda p: p.relative_to(skills_src).parts
            ):
                if path.name == ".DS_Store":
                    continue
                arcname = path.relative_to(skills_src).as_posix()
                tf.add(path, arcname=arcname, recursive=False)
    return buf.getvalue()
