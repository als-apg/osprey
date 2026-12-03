"""Claude Code tool names and deny entries that OSPREY enforces.

This is where the names of Claude Code's own tools, and the ``permissions.deny``
entries built from them, are defined. Each list is a separate policy and is
written out in full, never derived from another, so a rename in one list fails
a test instead of silently changing a second gate. The relations between them
are pinned by tests, not by construction. The one exception is
:data:`SHELL_TOOLS`, which two gates read directly so that they always agree on
what counts as a shell.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from osprey.utils.tool_rules import matches_denylist

#: Tool-name namespaces of MCP servers the agent CLI takes from somewhere other
#: than the rendered ``.mcp.json``: Claude Code plugins
#: (``mcp__plugin_<plugin>_<server>__<tool>``) and claude.ai connectors
#: (``mcp__claude_ai_<name>__<tool>``).
#:
#: Every launch is already strict about MCP servers, so neither kind loads;
#: these entries are the second line, for a path that loses that flag. A deny
#: cannot be reopened by an allow rule. Every floor spells them out rather than
#: unpacking this tuple, and ``tests/agent_runner/test_write_tools.py`` pins
#: that none drops them.
FOREIGN_MCP_NAMESPACES: tuple[str, ...] = ("mcp__plugin_*", "mcp__claude_ai_*")

#: Characters the agent CLI keeps in an MCP server's name when it forms tool
#: names; every other character becomes ``_``.
_MCP_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def foreign_mcp_namespace(server_name: str) -> str | None:
    """Return the :data:`FOREIGN_MCP_NAMESPACES` entry a server's tools fall under.

    The agent CLI names a server's tools ``mcp__<name>__<tool>``, with every
    character of ``<name>`` outside ``[A-Za-z0-9_-]`` replaced by ``_``. The
    entries match by case-sensitive prefix, as
    :func:`~osprey.utils.tool_rules.matches_denylist` does, so ``plugin.x`` falls
    under ``mcp__plugin_*`` and ``pluginx`` does not.

    Args:
        server_name: The server's name as declared in ``.mcp.json``.

    Returns:
        The first namespace entry that covers the server's tools, or ``None``.
    """
    prefix = f"mcp__{_MCP_NAME_UNSAFE.sub('_', server_name)}__"
    for entry in FOREIGN_MCP_NAMESPACES:
        if matches_denylist(prefix, (entry,)):
            return entry
    return None


#: Tools OSPREY denies outright in every generated ``.claude/settings.json``.
#:
#: This is the interactive permission layer's hard floor: entries land in
#: ``permissions.deny``, which Claude Code refuses without ever offering an
#: approval prompt. ``Bash`` and ``Edit`` are the two that matter most — they
#: are the unmediated shell-out and unmediated file-patch escape hatches around
#: every other control the profile installs. ``Monitor`` runs shell commands in
#: the background and ``EnterWorktree`` creates a git worktree on disk, so both
#: sit on the same floor and are denied in every session, whatever the
#: control-system write posture.
#:
#: Three consumers share this one definition, and they must not fork:
#:
#: * ``settings.json.j2`` renders it, in this order, into ``permissions.deny``
#:   (minus anything a facility lists under ``permissions.remove_deny``). It
#:   arrives there as the ``deny_defaults`` context key, written by
#:   :func:`osprey.cli.templates.claude_code.config_derived_context` so BOTH
#:   render paths carry it.
#: * The build lint
#:   :func:`osprey.cli.templates.claude_code._lint_write_tools_are_gated` checks
#:   that every write-capable built-in is either denied here or gated by a
#:   ``PreToolUse`` hook rule.
#: * ``tests/agent_runner/test_write_tools.py`` guards that the headless
#:   read-only floor is never more permissive than this interactive one.
#:
#: Order is load-bearing only in that it fixes the rendered array's order;
#: appending is always safe, reordering churns every built project's diff.
DENY_DEFAULTS: tuple[str, ...] = (
    "Bash",
    "Edit",
    "WebFetch",
    "WebSearch",
    "mcp__plugin_*",
    "mcp__claude_ai_*",
    # Runs shell commands in the background.
    "Monitor",
    # Creates a git worktree on disk.
    "EnterWorktree",
)

#: Built-in (non-MCP) Claude Code tools that can write to disk, execute shell
#: commands, or reach the network. Under ``permission_mode=bypassPermissions``
#: the settings.json allow/deny/ask layer is INERT, so for the headless,
#: read-only ``osprey query`` path these MUST be blocked via ``disallowed_tools``
#: or the read-only guarantee is hollow — e.g. ``Bash`` could ``caput`` a PV
#: (a hardware write) or ``rm`` files, entirely bypassing the MCP write guard.
#: This is a superset of the built-in (non-``mcp__``) entries in
#: :data:`DENY_DEFAULTS`; the ``mcp__`` entries reach the headless floor through
#: :data:`FOREIGN_MCP_NAMESPACES` in
#: :func:`~osprey.agent_runner.write_tools.read_only_disallowed_tools`.
#: test_write_tools.py guards that the headless floor never drifts below the
#: interactive deny policy. Every name is a tool the pinned CLI builds list,
#: checked by tests/agent_runner/test_tool_name_conformance.py.
READ_ONLY_DENIED_BUILTINS: tuple[str, ...] = (
    "Bash",
    "Edit",
    "Write",
    "NotebookEdit",
    "WebFetch",
    "WebSearch",
    # Runs shell commands in the background.
    "Monitor",
    # A job may not fire or schedule jobs.
    "Workflow",
    "CronCreate",
    "ScheduleWakeup",
    # Sends messages to other sessions, out of this run.
    "SendMessage",
    # Creates a git worktree on disk.
    "EnterWorktree",
)

#: Server-side tool denylist — tools that must NEVER be used by headless dispatch.
#: Defense-in-depth: the event dispatcher already restricts tools via triggers.yml,
#: but the worker blocks dangerous tools regardless of what the trigger requests.
DISPATCH_DENIED_TOOLS: frozenset[str] = frozenset(
    {
        "WebFetch",
        "WebSearch",
        "mcp__plugin_*",
        "mcp__claude_ai_*",
        # Arbitrary shell access from a headless, unattended run is never warranted —
        # the safety story is the per-trigger allowlist + MCP tools, not a raw shell.
        # ``Bash`` runs commands; ``TaskStop`` stops a background one. Deny both.
        # Every name here is a tool the pinned CLI build lists, which
        # tests/agent_runner/test_tool_name_conformance.py checks.
        "Bash",
        "TaskStop",
        # Runs shell commands in the background.
        "Monitor",
        # A job may not fire or schedule jobs.
        "Workflow",
        "CronCreate",
        "ScheduleWakeup",
        # Sends messages to other sessions, out of this run.
        "SendMessage",
        # Creates a git worktree on disk.
        "EnterWorktree",
        # A job may not fire jobs. ``trigger_config`` already refuses the whole
        # ``mcp__event_dispatcher__`` prefix when the triggers file is loaded; this
        # entry is the run-time floor, which holds whatever a dispatch request asks
        # for and whether or not the dispatcher is wired into the render at all.
        "mcp__event_dispatcher__manual_fire",
    }
)


def dispatch_denied_tools(denied_app_tools: object, job_servers: Iterable[str]) -> frozenset[str]:
    """The denylist one dispatch job runs under: the floor plus the render's app tools.

    ``denied_app_tools`` is the rendered config's ``dispatch.denied_app_tools``: the
    full names of the application tools no job may call, exact entries only. A
    ``*`` entry would deny by prefix, and every tool of an application shares its
    server's prefix, so such a list is not read as a list.

    When the list is missing or unreadable (not a list of exact tool names) the
    job fails closed without it: every server the job names that is not one of
    the framework's own is denied whole, as one ``mcp__<server>__*`` entry, so
    framework tools such as ``mcp__controls__channel_read`` stay usable.

    Args:
        denied_app_tools: The raw rendered value, ``None`` when the key is absent.
        job_servers: The MCP server segments of the job's tool names, as the agent
            CLI forms them (characters outside ``[A-Za-z0-9_-]`` already ``_``).

    Returns:
        :data:`DISPATCH_DENIED_TOOLS` extended by the listed names, or by one
        prefix entry per non-framework server when there is no readable list.
    """
    if isinstance(denied_app_tools, list) and all(
        isinstance(name, str) and name and not name.endswith("*") for name in denied_app_tools
    ):
        return DISPATCH_DENIED_TOOLS | frozenset(denied_app_tools)

    from osprey.registry.mcp import FRAMEWORK_SERVERS

    framework = {_MCP_NAME_UNSAFE.sub("_", name) for name in FRAMEWORK_SERVERS}
    return DISPATCH_DENIED_TOOLS | frozenset(
        f"mcp__{server}__*" for server in job_servers if server not in framework
    )


#: The ``permissions.deny`` entries every render must ship before a deployment
#: may run OPEN (``modules.web_terminals.auth.method: none``). Each is a
#: host-network egress path an agent can take from *outside* the python
#: executor, which is where the open-mode socket guard sits: a shell, the
#: background shell ``Monitor`` (which reaches the host network exactly as
#: ``Bash`` does), the two web tools, and every Claude Code plugin's MCP server.
#: The Playwright browser
#: server is a plugin, and ``mcp__plugin_*`` is the shipped entry that closes it.
#:
#: Every entry is spelled exactly as :data:`DENY_DEFAULTS` spells it — that
#: tuple is what ``settings.json.j2`` writes into the artifact this gate reads,
#: and the comparison is literal (see
#: :func:`~osprey.deployment.web_terminals.roster.settings_json_denies`).
#: A strict subset of it, deliberately: ``Edit`` and ``EnterWorktree`` write
#: files rather than reaching the network, and ``mcp__claude_ai_*`` is left out
#: because a
#: claude.ai connector runs in the provider's cloud, not on this host, so it is
#: no route back to the deployment's own terminals. Written out rather than
#: derived by filtering ``DENY_DEFAULTS``, so that a rename there fails a test
#: loudly instead of silently dropping an entry from this gate and weakening it
#: (``test_the_open_mode_egress_tools_are_spelled_as_the_template_ships_them``).
OPEN_MODE_EGRESS_TOOLS: tuple[str, ...] = (
    "Bash",
    "WebFetch",
    "WebSearch",
    "mcp__plugin_*",
    # Runs shell commands in the background.
    "Monitor",
)

#: Built-in Claude Code tools that can write — to the filesystem, or (``Bash``)
#: to anything the shell reaches. Every generated profile must gate each of
#: these — either by hard-denying it in ``permissions.deny`` or by matching it
#: with a ``PreToolUse`` hook rule — so a profile can never ship able to write
#: with no gate at all.
#:
#: ``Bash`` and ``Edit`` are here for the reason :data:`DENY_DEFAULTS` names
#: them first: they are the unmediated shell-out and unmediated file-patch
#: escape hatches around every other control the profile installs. ``Monitor``
#: runs shell commands in the background and ``EnterWorktree`` creates a git
#: worktree on disk, so they are here on the same grounds. The only gate of
#: ``Bash``, ``Edit``, ``Monitor`` and ``EnterWorktree`` in a shipped preset is
#: that :data:`DENY_DEFAULTS` denies them — and
#: ``claude_code.permissions.remove_deny`` lets a facility take that away.
#: Listing them here is what makes ``remove_deny`` of any one of them a build
#: failure unless something else actually gates the tool. For ``Edit`` the
#: build supplies that gate itself: lifting it selects the edit-guard hook
#: (:func:`~osprey.cli.templates.claude_code.edit_guard_hook_selection`).
#:
#: The memory-guard hook's ``Write|NotebookEdit`` matcher gates the other two
#: in the shipped presets; see
#: :func:`~osprey.cli.templates.claude_code._lint_write_tools_are_gated`. Every
#: name is a tool the pinned CLI builds list, checked by
#: ``tests/agent_runner/test_tool_name_conformance.py``.
WRITE_CAPABLE_BUILTINS: tuple[str, ...] = (
    "Bash",
    "Edit",
    "Write",
    "NotebookEdit",
    # Runs shell commands in the background.
    "Monitor",
    # Creates a git worktree on disk.
    "EnterWorktree",
)

#: The exact ``permissions.deny`` entry that blocks the agent's shell wholesale.
#: A *scoped* deny (``Bash(rm:*)``) constrains one command family and leaves the
#: shell otherwise usable, so only this literal counts as "Bash is denied".
BASH_DENY_ENTRY: str = "Bash"

#: The built-ins that run shell commands: ``Bash`` is the shell itself and
#: ``Monitor`` runs shell commands in the background. A render's agent has no
#: shell only when its ``permissions.deny`` carries **every** entry here as an
#: exact literal (a scoped deny constrains one command family, as
#: :data:`BASH_DENY_ENTRY` explains), so a render that lifts ``Monitor`` alone
#: still has an open shell.
#:
#: Unlike the lists above, this one set is read by two gates on purpose, so they
#: can never disagree about what counts as a shell: the roster's launch-token
#: guard (:func:`~osprey.deployment.web_terminals.roster.renders_with_open_shell`)
#: and the write-tier build refusal in
#: :func:`~osprey.cli.templates.claude_code._lint_write_tools_are_gated`.
SHELL_TOOLS: tuple[str, ...] = (BASH_DENY_ENTRY, "Monitor")
