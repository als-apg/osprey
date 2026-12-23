#!/usr/bin/env python3
"""
---
name: Edit Guard
description: Gates the Edit tool where a profile lifts it — refuses every path that decides what the agent may do, and every path executed code may not write
summary: Refuses Edit on the agent's own configuration, the render, the profile sources, the audit record and the env files
event: PreToolUse
tools: Edit
safety_layer: 0
wiring: standalone
timeout: 15
---

## Flow

```
stdin ──► Parse JSON ──unreadable──► DENY (nothing to judge)
              │
              ▼
         tool_name is Edit ──NO──► EXIT (no opinion)
              │
             YES
              ▼
         file_path, spelled two ways:
         as written (.. collapsed) and with symlinks followed
              │
              ▼
         Either spelling names
           a Claude Code configuration file,       ──YES──► DENY
           the rendered config or an env file,
           or a path executed code may not write?
              │
              NO
              ▼
         EXIT (no opinion: the permission flow decides)
```

## Details

``Edit`` is denied outright by the ``DENY_DEFAULTS`` floor. A profile that
lifts it with ``claude_code.permissions.remove_deny`` gets this hook wired by
the build: the selection follows the lift, never the profile's ``hooks:`` list,
so no render has a reachable ``Edit`` without it.

It refuses two sets of paths.

**What Claude Code reads to decide what the agent may do.** Any path with a
``.claude`` component, at any depth and under any root: settings, hooks, rules,
skills, agents and commands, in the render, in a subdirectory (Claude Code
loads a nested ``.claude/`` on demand) and in the user's home. Everything under
the Claude configuration directory (``$CLAUDE_CONFIG_DIR``, ``~/.claude`` when
unset) and the managed-settings directories. Any file named ``.mcp.json``,
``.claude.json``, ``CLAUDE.md`` or ``CLAUDE.local.md``, wherever it sits.
Memory files are inside this set: an agent saves a memory with ``Write``, which
the memory guard holds to the memory directory.

**What executed code may not write.** The python executor refuses agent code a
fixed set of deployment paths (the render zone ``build/``, the profile sources,
the agent record and its spool, the state zone, the runtime-minted material and
every path the profile names in ``protected_paths``), and carves the agent-data
root back out. This hook asks the framework for that same set
(``osprey.utils.workspace.protected_write_roots``), so the two writers cannot
disagree. It adds the rendered ``config.yml`` by its own location, the
control-context store inside the agent-data root (the write switch lives there)
and any file named ``.env`` or ``.env.*``, wherever it sits.

A path is judged under two spellings, and refused when either is protected: as
written, with ``~`` expanded, a relative path anchored on the session's working
directory and ``..`` collapsed; and with every symbolic link followed. The
first catches a protected name reached through a link that points elsewhere,
the second a link in a writable directory that points at a protected file.
Names are compared casefolded and Unicode-normalised, so ``.CLAUDE/Settings.json``
is the same file here as it is on a case-insensitive filesystem. On a
case-sensitive one that refuses a few names that differ only by case from a
protected one; the fold only widens the refusal.

This hook fails closed, unlike its siblings. An unreadable payload, a call
with no path, a path that cannot be resolved, a framework that cannot be
imported and a deployment whose config lacks the protected-path list are all
refused: every one of them is an ``Edit`` this hook cannot place, and an
``Edit`` it cannot place is not one it may let through.

It is a path guard on one tool, not a sandbox. It does not see a hard link to
a protected file, it does not stop a file being swapped for a link between the
check and the edit, and it has no opinion on the many files outside these sets
whose content is code (a script, a package in the interpreter's environment):
those reach the permission flow, where a person is asked. The boundary that
holds against an agent set on crossing it is the operating system's, where the
render and the profile sources belong to a different user.
"""

import contextlib
import json
import os
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: The exit status Claude Code reads as "block this tool call", whatever is on
#: stdout. The last resort when no deny payload could be written.
_EXIT_BLOCK = 2

#: The one tool this hook has an opinion about. Must stay in step with the
#: ``tools:`` matcher in the frontmatter above, which becomes the ``PreToolUse``
#: matcher verbatim.
_GUARDED_TOOL = "Edit"

_HOOK_NAME = "edit-guard"

#: A path with this component is Claude Code configuration, wherever it sits.
_CLAUDE_DIRNAME = ".claude"

#: File names Claude Code reads its servers, its state and its standing
#: instructions from, in any directory. Compared through :func:`_key`.
_CLAUDE_FILENAMES = frozenset({".mcp.json", ".claude.json", "claude.md", "claude.local.md"})

#: Where an administrator's managed settings live. They outrank every other
#: settings file, and are normally unwritable; named so that is not relied on.
_MANAGED_SETTINGS_DIRS = (
    "/etc/claude-code",
    "/Library/Application Support/ClaudeCode",
)

#: The rendered configuration file, as the render names it.
_CONFIG_FILENAME = "config.yml"

#: The env file name; ``.env.<anything>`` is refused with it.
_ENV_FILENAME = ".env"

#: The control-context store's directory inside the agent-data root. Imported
#: with the rest of the framework in :func:`_deployment_refusal`; this literal
#: serves the env-stamped root, which is checked before that import.
_CONTROL_STORE_DIRNAME = "control_target"

#: The variable a launcher stamps the agent-data root into.
_AGENT_DATA_ROOT_ENV = "OSPREY_AGENT_DATA_ROOT"


class Unplaceable(Exception):
    """The edit cannot be placed, so it is refused; ``str(exc)`` says why."""


def _key(name: str) -> str:
    """A path component as every comparison here reads it."""
    return unicodedata.normalize("NFC", name).casefold()


def _parts(path) -> tuple[str, ...]:
    """The components of *path*, each through :func:`_key`."""
    return tuple(_key(part) for part in Path(path).parts)


def _under(parts: tuple[str, ...], root) -> bool:
    """Whether *parts* names *root* or something inside it."""
    root_parts = _parts(root)
    return bool(root_parts) and parts[: len(root_parts)] == root_parts


def _both(path) -> list[Path]:
    """*path* as written and with symlinks followed, absolute, deduplicated.

    Raises:
        Unplaceable: The path is not absolute after ``~`` expansion, or cannot
            be resolved.
    """
    expanded = os.path.expanduser(str(path))
    if not os.path.isabs(expanded):
        raise Unplaceable(f"{path} is not an absolute path")
    try:
        resolved = Path(expanded).resolve()
        # A link loop is returned half-followed rather than raised, so a link
        # left in the result means the target was never reached.
        unfollowed = any(step.is_symlink() for step in (resolved, *resolved.parents))
    except (OSError, RuntimeError, ValueError) as exc:
        raise Unplaceable(f"{path} cannot be resolved ({exc.__class__.__name__})") from exc
    if unfollowed:
        raise Unplaceable(f"{path} runs through a symbolic link that cannot be followed")
    return list(dict.fromkeys([Path(os.path.normpath(expanded)), resolved]))


def target_spellings(file_path: str, cwd: str) -> list[Path]:
    """The spellings an edit's target is judged under.

    Args:
        file_path: The path the tool call named, unmodified.
        cwd: The session's working directory, which a relative path is anchored on.

    Returns:
        The path as written (``~`` expanded, anchored, ``..`` collapsed) and
        with every symbolic link followed.

    Raises:
        Unplaceable: The path holds a NUL, is relative with nothing to anchor
            it on, or cannot be resolved.
    """
    if "\0" in file_path:
        raise Unplaceable("the path holds a NUL character")
    expanded = os.path.expanduser(file_path)
    if not os.path.isabs(expanded):
        if not cwd or not os.path.isabs(cwd):
            raise Unplaceable("the path is relative and the session names no working directory")
        expanded = os.path.join(cwd, expanded)
    return _both(expanded)


def claude_config_dirs() -> list[Path]:
    """The Claude Code configuration directories no ``.claude`` component names.

    ``~/.claude`` is refused by its name, like every other ``.claude``
    directory. A relocated ``$CLAUDE_CONFIG_DIR`` and the managed-settings
    directories carry no such component, so they are listed, in both spellings.
    """
    configured = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    roots = [configured] if configured else []
    roots.extend(_MANAGED_SETTINGS_DIRS)
    dirs: list[Path] = []
    for root in roots:
        dirs.extend(_both(os.path.abspath(os.path.expanduser(root))))
    return dirs


def claude_refusal(parts: tuple[str, ...], config_dirs: list[Path]) -> str | None:
    """Why one spelling is Claude Code configuration, or ``None`` when it is not."""
    if _CLAUDE_DIRNAME in parts:
        return "it is inside a .claude directory, which Claude Code reads its configuration from"
    if parts and parts[-1] in _CLAUDE_FILENAMES:
        return (
            "Claude Code reads its servers, state or standing instructions from a file of that name"
        )
    for config_dir in config_dirs:
        if _under(parts, config_dir):
            return "it is inside the Claude Code configuration directory"
    return None


def env_file_refusal(parts: tuple[str, ...]) -> str | None:
    """Why one spelling is a file named ``.env`` or ``.env.*``, or ``None``."""
    name = parts[-1] if parts else ""
    if name == _ENV_FILENAME or name.startswith(_ENV_FILENAME + "."):
        return "it is an env file, which holds the deployment's secrets and settings"
    return None


def _deployment_refusal(spellings: list[tuple[str, ...]], hook_input: dict) -> str | None:
    """Why the edit lands on a path of the deployment the agent may not write.

    Raises:
        Unplaceable: The framework cannot be imported, or a deployment's config
            does not carry the protected-path list.
    """
    from osprey_hook_log import (
        get_project_dir,
        get_repo_root,
        load_osprey_config,
        locate_osprey_config,
    )

    config_path = locate_osprey_config(hook_input)
    project_dir = get_project_dir(hook_input)
    config_files = [config_path]
    if project_dir:
        config_files.append(Path(project_dir) / _CONFIG_FILENAME)
    for config_file in config_files:
        for spelled in _both(Path(config_file).absolute()):
            if any(parts == _parts(spelled) for parts in spellings):
                return "it is the rendered configuration, which is rebuilt from the profile"

    stamped = os.environ.get(_AGENT_DATA_ROOT_ENV, "").strip()
    if stamped and os.path.isabs(os.path.expanduser(stamped)):
        for store in _both(Path(stamped) / _CONTROL_STORE_DIRNAME):
            if any(_under(parts, store) for parts in spellings):
                return "it is inside the control-context store, which holds the write switch"

    try:
        from osprey.utils.workspace import (
            PROFILE_FILENAME,
            load_protected_paths,
            permitted_write_roots,
            protected_write_roots,
            read_protected_paths,
            source_zone_entries,
        )
        from osprey_connectors.posture_store import STATE_DIR_NAME
    except Exception as exc:
        raise Unplaceable(
            "the OSPREY framework cannot be imported by the hook's interpreter, so the "
            "deployment's protected paths are unknown"
        ) from exc

    root = Path(get_repo_root(hook_input)).expanduser().absolute()
    config = load_osprey_config(hook_input)
    if (root / PROFILE_FILENAME).is_file():
        entries, finding = load_protected_paths(config_path)
        if finding is not None:
            raise Unplaceable(
                f"{finding}, so the paths this deployment's profile names cannot be "
                "protected. Run `osprey build`"
            )
    else:
        reading = read_protected_paths(config)
        entries = reading.entries if reading.present else ()

    permitted = permitted_write_roots(root, config)
    protected = protected_write_roots(
        root,
        source_entries=source_zone_entries(),
        entries=entries,
        permitted_roots=permitted,
    )
    # Both spellings of every root: a root is itself reachable through a link.
    permitted_spelled = [s for p in permitted for s in _both(p)]
    protected_spelled = [s for p in protected for s in _both(p)]
    for parts in spellings:
        inside = [p for p in permitted_spelled if _under(parts, p)]
        if inside:
            if any(_under(parts, p / STATE_DIR_NAME) for p in inside):
                return "it is inside the control-context store, which holds the write switch"
            continue
        for path in protected_spelled:
            if _under(parts, path):
                return f"{path} is protected: it is rebuilt from the profile or written by OSPREY alone"
    return None


def edit_refusal(file_path: str, hook_input: dict) -> str | None:
    """Why an edit of *file_path* is refused, or ``None`` when this hook has no opinion.

    Args:
        file_path: The path the tool call named, unmodified.
        hook_input: The parsed hook payload.

    Returns:
        A clause naming the reason, or ``None``.

    Raises:
        Unplaceable: The edit cannot be placed; the caller refuses it.
    """
    cwd = hook_input.get("cwd")
    paths = target_spellings(file_path, cwd if isinstance(cwd, str) else "")
    spellings = [_parts(path) for path in paths]
    config_dirs = claude_config_dirs()
    for parts in spellings:
        reason = claude_refusal(parts, config_dirs) or env_file_refusal(parts)
        if reason:
            return reason
    return _deployment_refusal(spellings, hook_input)


def _deny(message: str) -> dict:
    """Build the PreToolUse deny payload carrying *message*."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": f"\U0001f512 EDIT DENIED\n\n{message}",
        }
    }


def decide(hook_input: object) -> tuple[str, str, str] | None:
    """Judge one payload.

    Args:
        hook_input: The parsed stdin payload, or whatever stood in its place.

    Returns:
        ``None`` for no opinion, else ``(subject, reason, message)``: what the
        refusal is about, its short machine-readable reason and the text the
        agent is shown.
    """
    if not isinstance(hook_input, dict):
        return _GUARDED_TOOL, "unreadable_payload", "The hook payload could not be read."

    tool_name = hook_input.get("tool_name")
    if isinstance(tool_name, str) and tool_name and tool_name != _GUARDED_TOOL:
        return None

    tool_input = hook_input.get("tool_input")
    file_path = tool_input.get("file_path") if isinstance(tool_input, dict) else None
    if tool_name != _GUARDED_TOOL or not isinstance(file_path, str) or not file_path:
        return _GUARDED_TOOL, "no_path", "The call names no tool or no file path."

    try:
        reason = edit_refusal(file_path, hook_input)
    except Unplaceable as exc:
        return file_path, "unplaceable", f"{exc}. An edit that cannot be placed is refused."
    except Exception as exc:
        return (
            file_path,
            "guard_error",
            f"The edit guard failed ({exc.__class__.__name__}), so the edit is refused.",
        )
    if reason is None:
        return None
    return (
        file_path,
        "protected_path",
        f"Edit may not modify {file_path}: {reason}. Configuration changes are made in "
        "the profile and reach the agent through `osprey build`.",
    )


def _record(hook_input: object, verdict: tuple[str, str, str] | None) -> None:
    """Log the decision and put a refusal on the agent record."""
    from osprey_hook_log import AUDIT_DECISION_REFUSED, emit_audit, log_hook

    payload = hook_input if isinstance(hook_input, dict) else {}
    if verdict is None:
        log_hook(_HOOK_NAME, payload, status="ok", detail="no-opinion")
        return
    subject, reason, _ = verdict
    log_hook(_HOOK_NAME, payload, status="deny", detail=f"{reason} path={subject}")
    emit_audit(_HOOK_NAME, payload, decision=AUDIT_DECISION_REFUSED, subject=subject, reason=reason)


def main() -> int:
    """Run the hook: one decision written whole, then the record.

    Returns:
        The exit status. ``0`` carries the decision on stdout;
        :data:`_EXIT_BLOCK` is the refusal when nothing could be written there.
    """
    hook_input: object = None
    with contextlib.suppress(Exception):
        hook_input = json.load(sys.stdin)
    try:
        verdict = decide(hook_input)
        if verdict is not None:
            sys.stdout.write(json.dumps(_deny(verdict[2])))
            sys.stdout.flush()
    except BaseException:  # no failure here may let the edit through
        sys.stderr.write("EDIT DENIED: the edit guard failed.\n")
        return _EXIT_BLOCK
    # The decision is out. The record never costs it.
    with contextlib.suppress(Exception):
        _record(hook_input, verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
