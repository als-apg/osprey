"""Headless agent-run primitives shared across the OSPREY package.

These symbols are extracted from ``tests/e2e/sdk_helpers.py`` so they can be
imported by production code (e.g. ``osprey query``) without depending on the
test tree.  The test module re-imports from here and deletes its own copies so
there is a single source of truth.

The SDK import block mirrors the pattern in ``sdk_helpers.py``: the whole
module remains importable even when ``claude_agent_sdk`` is not installed; only
the runtime paths that actually USE the SDK will fail in that case.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from claude_agent_sdk import (
        CanUseTool,
        ClaudeAgentOptions,
        ClaudeSDKClient,
        HookCallback,
        McpServerConfig,
        PermissionMode,
        ResultMessage,
        SettingSource,
        SystemMessage,
        ToolResultBlock,
    )
    from claude_agent_sdk.types import SystemPromptFile, SystemPromptPreset

# SDK imports — keep module importable even when SDK is absent.
try:
    from claude_agent_sdk import (
        ClaudeAgentOptions,
        HookMatcher,
        ResultMessage,
        SystemMessage,
    )

    HAS_SDK = True
except ImportError:
    HAS_SDK = False

from osprey.agent_runner import launcher
from osprey.agent_runner.clean_env import TASK_TOOLS_ENV
from osprey.agent_runner.errors import AgentCliUnavailableError, McpNotReadyError
from osprey.agent_runner.events import (
    AgentEvent,
    TextEvent,
    ToolResultEvent,
    ToolUseEvent,
    translate_message,
)
from osprey.agent_runner.launcher import RENDERED_MCP_CONFIG
from osprey.infrastructure.proxy.lifecycle import start_proxy_for
from osprey.utils.facility import DEFAULT_FACILITY_ZONE, is_zone_name

logger = logging.getLogger(__name__)

#: The Claude Code flag that keeps a run's transcript off disk.
NO_SESSION_PERSISTENCE_FLAG = "no-session-persistence"

#: The Claude Code flag that echoes each prompt where the agent takes it in.
REPLAY_USER_MESSAGES_FLAG = "replay-user-messages"

#: The largest message a run's stream may carry, in bytes. The CLI writes each
#: message as one line, and the SDK ends the run on a longer one (its own
#: default is 1 MiB). A main-session tool result carries its content twice, in
#: the message and in the ``tool_use_result`` echo beside it, so a picture a
#: tool returns inline crosses 1 MiB from about 384 KiB. The largest picture
#: OSPREY returns inline is a logbook rendition of up to 3.5 MiB
#: (``osprey.imaging.formats.RENDITION_MAX_BYTES``): 4.7 MiB base64, doubled
#: about 9.4 MiB. 16 MiB holds that with the text beside it and still bounds a
#: runaway line.
SDK_MESSAGE_MAX_BYTES = 16 * 1024 * 1024

# ---------------------------------------------------------------------------
# Internal support: provider / spec resolution
# ---------------------------------------------------------------------------
# These helpers back sdk_env() and resolve_default_model().  They are NOT part
# of the public __all__ but live here because they have no other production
# home yet (they were in the test tree alongside the consumers).


def _apply_e2e_overrides(spec: Any) -> Any:
    """Apply suite-wide CBORG model-matrix overrides to a resolved spec.

    This is the single chokepoint every routing consumer goes through
    (``provider_env_for_project``, ``resolve_default_model``,
    and ``run_sdk_query``'s default model), so forcing the spec here keeps
    the build env, the SDK ``model=`` argument, and the proxy base URL
    mutually consistent.

    * ``OSPREY_E2E_FORCE_MODEL`` — collapse the main model, every agent's
      model and Claude Code's three alias models onto one model id, and
      rewrite the model env vars to match — ``CLAUDE_CODE_SUBAGENT_MODEL``
      included, because an agent's ``model:`` frontmatter names its id
      directly.
    * ``OSPREY_E2E_PROXY_BASE_URL`` — point ``ANTHROPIC_BASE_URL`` at the
      in-process translation proxy (set by the session fixture in
      tests/e2e/conftest.py for OpenAI-protocol / open models). Anthropic-
      protocol CBORG models (``claude-*``) leave this unset and route direct.

    Inert (returns the spec unchanged) when neither var is set, so normal
    e2e runs are unaffected.
    """
    if spec is None:
        return None
    force_model = os.environ.get("OSPREY_E2E_FORCE_MODEL")
    proxy_base = os.environ.get("OSPREY_E2E_PROXY_BASE_URL")
    if not force_model and not proxy_base:
        return spec

    import dataclasses

    changes: dict[str, Any] = {}
    env_block = dict(spec.env_block)
    if force_model:
        from osprey.agent_runner.provider_env import TIER_MODEL_ENV_VARS

        changes["default_model_id"] = force_model
        changes["alias_models"] = dict.fromkeys(spec.alias_models, force_model)
        changes["agent_models"] = dict.fromkeys(spec.agent_models, force_model)
        # Force exactly ANTHROPIC_MODEL plus the alias-model vars, derived from
        # the single TIER_MODEL_ENV_VARS source so this key set cannot drift
        # from resolve()'s env_block. Only keys actually present in env_block
        # are rewritten.
        forced_keys = {"ANTHROPIC_MODEL"} | set(TIER_MODEL_ENV_VARS.values())
        for key in forced_keys:
            if key in env_block:
                env_block[key] = force_model
        env_block["CLAUDE_CODE_SUBAGENT_MODEL"] = force_model
    if proxy_base:
        from osprey.agent_runner.provider_env import base_url_env

        env_block.update(base_url_env(proxy_base))
    return dataclasses.replace(spec, env_block=env_block, **changes)


def _secrets_dir(project_dir: Path) -> Path:
    """The directory whose ``.env`` holds the secrets *project_dir*'s config needs.

    Callers here hand over the RENDER — ``<repo>/build``, the directory holding
    ``config.yml``. Secrets are not in it and must not be: ``.env`` is the
    durable secrets zone at the repo root, deliberately outside the zone every
    ``osprey build`` wipes. Reading ``.env`` beside the config therefore reads
    nothing at all, leaving ``${VAR}`` expansion with ``os.environ`` alone —
    which is why a provider whose ``base_url``/``api_key`` lives only in the
    repo's ``.env`` resolved to a literal placeholder here while the same
    deployment authenticated fine under ``osprey chat``.

    Resolved through the helper the runtime resolves a repo root with, so a flat
    directory that holds its own ``config.yml`` still answers itself — the
    previous behaviour, kept for every caller that passes one.
    """
    from osprey_connectors.workspace import repo_root_for_config

    return repo_root_for_config(Path(project_dir) / "config.yml")


def _resolve_project_spec(project_dir: Path, *, provider: str | None = None) -> Any:
    """Return the project's ``ClaudeCodeModelSpec`` or ``None``.

    Reads ``config.yml`` and runs the same resolver ``osprey chat``
    uses, so test routing matches production exactly.  Surfaces any unexpected
    error (missing config, YAML parse failure, resolver import failure) rather
    than masking it as ``None``.

    Args:
        project_dir: Path to an initialized OSPREY project — the render holding
            ``config.yml``.
        provider: When given, overrides ``claude_code.provider`` in the loaded
            config before resolving — used by cross-provider model sweeps in
            the benchmark runner.
    """
    from osprey.agent_runner.provider_env import load_provider_spec

    # load_provider_spec reads config.yml and expands ${VAR} in provider config
    # (e.g. a custom provider's base_url: ${ARGO_PROD_URL}) against an
    # os.environ + project .env overlay before resolving. The overlay is taken
    # from the repo's secrets zone (see _secrets_dir), which is the same pairing
    # the dispatch worker and `osprey chat` read the spec with. The e2e/benchmark
    # override is applied last so it still wins (and is inert in production).
    env_dir = _secrets_dir(project_dir)
    spec = load_provider_spec(project_dir, env_dir=env_dir, provider=provider)
    return _apply_e2e_overrides(spec)


def provider_env_for_project(project_dir: Path, *, provider: str | None = None) -> dict[str, str]:
    """Resolve provider env vars so the SDK routes to the project's provider.

    Without this, the Claude CLI defaults to ``api.anthropic.com``
    using whatever ambient ``ANTHROPIC_API_KEY`` happens to be set — which
    is the wrong endpoint for cborg/als-apg projects and 404s on model
    aliases like ``anthropic/claude-haiku``.

    Args:
        project_dir: Path to an initialized OSPREY project.
        provider: When given, overrides ``claude_code.provider`` in the loaded
            config before resolving — used by cross-provider model sweeps in
            the benchmark runner.

    Returns:
        Env dict with ``ANTHROPIC_BASE_URL``, the auth-token var, the tier-model
        vars, and the *raw* upstream secret var (see below), populated from the
        configured provider. It also carries ``ANTHROPIC_CUSTOM_HEADERS`` whenever
        the operator set one or the gateway attributes spend.

    Raises:
        RuntimeError: When the project has no resolvable provider.

    Notes:
        Two distinct auth vars are propagated because the project has two LLM
        call paths:

        * The Claude CLI / SDK authenticates via ``spec.auth_env_var``
          (e.g. ``ANTHROPIC_AUTH_TOKEN`` for proxy providers).
        * The in-context channel-finder benchmark spawns an MCP **stdio**
          subprocess that inherits only a tiny safe-list (HOME, PATH, …) and
          then expands ``config.yml``'s ``api_key: ${SECRET}`` against its own
          environment. So the *raw* ``spec.auth_secret_env`` var must be carried
          through explicitly, or the literal ``${SECRET}`` reaches litellm and
          401s. For proxy providers (cborg/als-apg) the two var names differ;
          for anthropic-direct they coincide.

        The deployment's ``.env`` — at the repo root, not beside the config
        being read (see :func:`_secrets_dir`) — is honoured first, so a
        freshly-configured key overrides a stale shell export (mirrors
        ``inject_provider_env``).
    """
    spec = _resolve_project_spec(project_dir, provider=provider)
    if spec is None:
        raise RuntimeError(
            f"Project at {project_dir} has no resolvable provider: its config.yml "
            "sets no claude_code.provider. Set `provider:` in profile.yml and run "
            "`osprey build`."
        )
    env: dict[str, str] = dict(spec.env_block)

    # Overlay the deployment's .env so freshly-configured keys win over stale
    # shell exports; strictly a superset of reading os.environ alone. Uses the
    # shared overlay helper (no circular import: resolver never imports primitives),
    # against the repo's secrets zone rather than the render — see _secrets_dir.
    from osprey.agent_runner.clean_env import CLAUDE_LOGIN_TOKEN_ENV
    from osprey.agent_runner.provider_env import (
        _env_lookup,
        login_token_allowed,
        provider_base_url_env,
    )

    lookup: dict[str, str] = _env_lookup(_secrets_dir(project_dir))

    secret = lookup.get(spec.auth_secret_env) if spec.auth_secret_env else None
    if not login_token_allowed(spec, secret, os.environ):
        # Blanked, not left out: the SDK lays this mapping over os.environ, so
        # an absent key would inherit a token this launch must not carry.
        env[CLAUDE_LOGIN_TOKEN_ENV] = ""

    if spec.auth_secret_env and secret:
        if spec.auth_env_var:
            env[spec.auth_env_var] = secret
        # Raw secret for the MCP-subprocess ${SECRET} expansion (see Notes).
        env[spec.auth_secret_env] = secret

    # Endpoint counterpart of the raw-secret carry-through. A config may spell a
    # gateway endpoint as ``base_url: ${SOME_GATEWAY_URL}``, which the MCP
    # subprocess expands against its own environment; ANTHROPIC_BASE_URL in the
    # env block does not stand in for it, being the CLI's own variable and
    # stripped of its ``/v1``. Unset, the placeholder resolves to nothing and the
    # provider falls back to whatever endpoint it ships, or refuses the call.
    base_url_var = provider_base_url_env(spec.provider)
    if base_url_var:
        base_url = lookup.get(base_url_var)
        if base_url:
            env[base_url_var] = base_url

    # The operator's own request headers (from the shell or the .env) ride into the
    # launch env, and a LiteLLM gateway's spend attribution is merged into them, as
    # inject_provider_env does for the launch paths that share os.environ.
    from osprey.models.spend_attribution import CUSTOM_HEADERS_ENV, apply_attribution_env

    operator_headers = lookup.get(CUSTOM_HEADERS_ENV)
    if operator_headers:
        env[CUSTOM_HEADERS_ENV] = operator_headers
    apply_attribution_env(env, spec.gateway)
    return env


# ---------------------------------------------------------------------------
# Tool trace dataclass
# ---------------------------------------------------------------------------


@dataclass
class ToolTrace:
    """Lightweight record of a single tool call for observability."""

    name: str
    input: dict[str, Any]
    result: str | None = None
    is_error: bool = False
    tool_use_id: str | None = None
    parent_tool_use_id: str | None = None


@dataclass
class SDKWorkflowResult:
    """Aggregated result from an SDK query run."""

    tool_traces: list[ToolTrace] = field(default_factory=list)
    text_blocks: list[str] = field(default_factory=list)
    system_messages: list[SystemMessage] = field(default_factory=list)
    result: ResultMessage | None = None
    # Authoritative MCP server snapshot from ``ClaudeSDKClient.get_mcp_status()``
    # captured just before the prompt is sent (see ``await_mcp_ready``). Each entry
    # is an ``McpServerStatus`` object (SDK) or raw dict: {name, status, tools, ...}.
    # Empty when the runner used the one-shot ``query()`` path with no client to poll.
    # This is the ground-truth infra-vs-model discriminator: a failure where the
    # expected tool is absent here is INFRA (server never registered); present-but-
    # unused is MODEL.
    mcp_servers: list[Any] = field(default_factory=list)

    @property
    def tool_names(self) -> list[str]:
        """Ordered list of tool names that were called."""
        return [t.name for t in self.tool_traces]

    @property
    def mcp_server_status(self) -> dict[str, str]:
        """``{'controls': 'connected', 'python': 'connected', ...}`` from the
        captured ``get_mcp_status()`` snapshot. Empty if no snapshot was taken."""
        return {s.get("name", "?"): s.get("status", "unknown") for s in self.mcp_servers}

    @property
    def registered_tools(self) -> list[str]:
        """Flattened ``mcp__<server>__<tool>`` names that the MCP handshake exposed.

        Built from the captured snapshot, so it reflects what the model could
        actually call — not what it chose to call (that is ``tool_names``)."""
        out: list[str] = []
        for s in self.mcp_servers:
            server = s.get("name", "")
            for t in s.get("tools", []) or []:
                tname = t.get("name") if isinstance(t, dict) else t
                if tname:
                    out.append(f"mcp__{server}__{tname}")
        return out

    def tool_was_registered(self, tool: str) -> bool | None:
        """Was *tool* (e.g. ``mcp__controls__channel_write``) exposed by the MCP
        handshake? ``None`` if no snapshot is available (cannot tell)."""
        if not self.mcp_servers:
            return None
        return tool in self.registered_tools

    @property
    def repeated_tool_calls(self) -> dict[str, int]:
        """``{'<tool>::<input-digest>': count}`` for any call issued more than
        once. A high count on a delegation tool is the fingerprint of a
        non-convergence loop."""
        from collections import Counter

        keys = [
            f"{t.name}::{json.dumps(t.input, sort_keys=True, default=str)}"
            for t in self.tool_traces
        ]
        return {k: n for k, n in Counter(keys).items() if n > 1}

    @property
    def has_redelegation_loop(self) -> bool:
        """True if a subagent-spawning tool (``Agent``/``Task*``) was re-issued
        with identical input 3+ times — model non-convergence (a MODEL timeout),
        distinct from slow-but-progressing proxy latency (INFRA). Lets a
        ``resource_timeout`` failure be bucketed from the recorded artifact
        instead of guessed."""
        for key, n in self.repeated_tool_calls.items():
            name = key.split("::", 1)[0]
            if n >= 3 and (name == "Agent" or name.startswith("Task")):
                return True
        return False

    @property
    def cost_usd(self) -> float | None:
        """Total cost from the ResultMessage."""
        return self.result.total_cost_usd if self.result else None

    @property
    def num_turns(self) -> int | None:
        """Number of agentic turns from the ResultMessage."""
        return self.result.num_turns if self.result else None

    @property
    def input_tokens(self) -> int:
        """Total input tokens (raw + cache creation + cache read)."""
        usage: dict[str, Any] | None = getattr(self.result, "usage", None)
        if not usage:
            return 0
        return (
            int(usage.get("input_tokens", 0))
            + int(usage.get("cache_creation_input_tokens", 0))
            + int(usage.get("cache_read_input_tokens", 0))
        )

    @property
    def output_tokens(self) -> int:
        """Total output tokens."""
        usage: dict[str, Any] | None = getattr(self.result, "usage", None)
        if not usage:
            return 0
        return int(usage.get("output_tokens", 0))

    def tools_matching(self, substring: str) -> list[ToolTrace]:
        """Return all tool traces whose name contains *substring*."""
        return [t for t in self.tool_traces if substring in t.name]


# ---------------------------------------------------------------------------
# Public primitives
# ---------------------------------------------------------------------------


#: Upstream Anthropic model, used only when a project resolves no provider spec
#: at all — a deployment on a gateway names its own ids.
_FALLBACK_MODEL = "claude-sonnet-5"


def resolve_default_model(project_dir: Path, *, provider: str | None = None) -> str:
    """The project's main model id.

    Reads ``config.yml`` and returns the deployment's main model —
    ``claude_code.default_model``, else the provider entry's
    ``default_model`` — falling back to the upstream Anthropic default when no
    spec is configured. Resolving through the project's own provider is what
    keeps a caller from naming a vendor id a gateway-fronted deployment does
    not serve.

    Args:
        project_dir: Path to an initialized OSPREY project.
        provider: When given, overrides ``claude_code.provider`` in the loaded
            config before resolving — used by cross-provider model sweeps.

    Returns:
        Model identifier string suitable for passing to the Claude Agent SDK
        ``model=`` argument.
    """
    spec = _resolve_project_spec(project_dir, provider=provider)
    if spec is not None:
        model_id: str = spec.default_model_id
        return model_id
    return _FALLBACK_MODEL


def resolve_chat_models(project_dir: Path) -> list[str]:
    """The model ids the project's agent can be switched to, main model first.

    The ids the provider entry lists as served. A provider that lists none
    offers the models Claude Code's three aliases resolve to. The main model
    is always offered, first, so the list names the model a chat starts on.

    Args:
        project_dir: Path to an initialized OSPREY project.

    Returns:
        Distinct model ids, in the provider's order after the main model.
    """
    spec = _resolve_project_spec(project_dir)
    if spec is None:
        return [_FALLBACK_MODEL]
    offered = spec.served_models or list(spec.alias_models.values())
    return list(dict.fromkeys([spec.default_model_id, *offered]))


def sdk_env(project_dir: Path | None = None, *, provider: str | None = None) -> dict[str, str]:
    """Return env overrides for the SDK subprocess.

    Always sets ``CLAUDECODE=""`` to bypass the nested-session guard
    (JavaScript treats "" as falsy). When ``project_dir`` is provided,
    also injects the project's resolved provider env block so the
    CLI talks to the configured provider (cborg, als-apg, anthropic-direct)
    instead of falling through to ``api.anthropic.com``.

    Also sets ``CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`` so subagent
    delegation runs **synchronously** in the foreground. Since Claude Code CLI
    2.1.x, when the agent launches parallel subagents the CLI auto-backgrounds
    them: the ``Agent`` tool returns ``"Async agent launched successfully"``,
    the turn ends, and the subagent results arrive later as a
    ``<task-notification>`` on a *new* turn. Our SDK drain
    (``receive_response()``) stops at the first ``ResultMessage``, so it never
    sees that continuation — the agent would end at "I've launched the
    investigations" with none of the delegated results, silently under-running
    every benchmark and e2e that relies on delegation. Disabling background
    tasks makes the ``Agent`` tool block to completion and inject the subagent
    output back into the same turn (``status: "completed"``), matching what an
    interactive session ultimately converges to. The trade-off is that parallel
    delegations run sequentially rather than concurrently — a wall-clock cost we
    accept for deterministic, complete single-drain runs.

    When ``project_dir`` is provided, also sets ``TZ`` to the project's
    facility timezone (``system.timezone``, else UTC). The SDK subprocess then
    runs on the facility clock, as the deployed containers do, so the date the
    CLI tells the agent is "today" matches the calendar the deployment's data —
    archiver events, logbook entries — is anchored in.

    Args:
        project_dir: Optional path to an initialized OSPREY project.  When
            omitted only the ``CLAUDECODE`` bypass is returned.
        provider: When given, overrides ``claude_code.provider`` in the loaded
            config before resolving — used by cross-provider model sweeps in
            the benchmark runner.  Has no effect when ``project_dir`` is
            ``None``.

    Returns:
        Env dict to merge into the SDK options ``env`` field.
    """
    env: dict[str, str] = {
        "CLAUDECODE": "",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
    }
    if project_dir is not None:
        env.update(provider_env_for_project(project_dir, provider=provider))
        env["TZ"] = _project_facility_zone(project_dir)
    return env


def _project_facility_zone(project_dir: Path) -> str:
    """The project's ``system.timezone``, or UTC when absent, unreadable or invalid.

    A plain YAML read rather than the config loader: resolving the zone must
    never fail a run whose provider block already resolved. An unknown zone
    name degrades to UTC with a warning, the facility-timezone resolver's
    contract.
    """
    import yaml

    try:
        config = yaml.safe_load((project_dir / "config.yml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return DEFAULT_FACILITY_ZONE
    system = config.get("system") if isinstance(config, dict) else None
    zone = system.get("timezone") if isinstance(system, dict) else None
    if zone is None:
        return DEFAULT_FACILITY_ZONE
    if not isinstance(zone, str) or not is_zone_name(zone):
        logger.warning(
            "system.timezone %r in %s is not an IANA zone name; running the agent on UTC",
            zone,
            project_dir / "config.yml",
        )
        return DEFAULT_FACILITY_ZONE
    return zone


def combined_text(result: SDKWorkflowResult) -> str:
    """Combine all text blocks and tool results into a single searchable string.

    Args:
        result: A completed SDK workflow result.

    Returns:
        Lower-cased concatenation of all assistant text blocks and every
        non-empty tool-result string, joined by spaces.
    """
    parts = list(result.text_blocks)
    parts.extend(trace.result for trace in result.tool_traces if trace.result)
    return " ".join(parts).lower()


def _record_event(
    event: AgentEvent,
    text_blocks: list[str],
    tool_traces: list[ToolTrace],
    pending: dict[str, ToolTrace],
) -> None:
    """Fold one event record into a run's text and tool traces.

    Text is appended to *text_blocks*. A tool call becomes a :class:`ToolTrace`
    on *tool_traces* and waits in *pending* under its ``tool_use_id``; a tool
    result fills in the pending trace it names, and is dropped when none is
    pending. Every other record carries nothing for these accumulators.

    Args:
        event: One record from :func:`~osprey.agent_runner.events.translate_message`.
        text_blocks: The run's assistant text, in order.
        tool_traces: The run's tool calls, in order.
        pending: ``tool_use_id`` → the trace awaiting its result.
    """
    if isinstance(event, TextEvent):
        text_blocks.append(event.text)
    elif isinstance(event, ToolUseEvent):
        trace = ToolTrace(
            name=event.name,
            input=event.input,
            tool_use_id=event.tool_use_id,
            parent_tool_use_id=event.parent_tool_use_id,
        )
        tool_traces.append(trace)
        pending[event.tool_use_id] = trace
    elif isinstance(event, ToolResultEvent):
        matched = pending.get(event.tool_use_id)
        if matched is None:
            return
        matched.result = event.text
        matched.is_error = event.is_error


def _ingest_tool_result(block: ToolResultBlock, pending_tools: dict[str, ToolTrace]) -> None:
    """Match a ToolResultBlock to its pending ToolTrace and populate result/is_error.

    ToolResultBlocks arrive in ``UserMessage.content`` (per Anthropic API
    contract: tool_use is assistant output, tool_result is user input back to
    the model). They may also appear in ``AssistantMessage`` when the SDK
    forwards them.

    Args:
        block: The tool result block to ingest.
        pending_tools: Map of tool_use_id to the ToolTrace awaiting its result.
    """
    event = ToolResultEvent(
        tool_use_id=block.tool_use_id,
        content=block.content,
        is_error=bool(block.is_error),
        parent_tool_use_id=None,
    )
    _record_event(event, [], [], pending_tools)


# ---------------------------------------------------------------------------
# Shared SDK wiring: option building + response draining
# ---------------------------------------------------------------------------
# These back both the single-turn ``run_query`` and the multi-turn
# ``agent_session`` so provider routing and stream parsing are identical across
# entry points — there is one place to fix a routing bug or a message-type gap.


def build_agent_options(
    project_dir: Path,
    *,
    disallowed_tools: Sequence[str],
    max_turns: int | None = 25,
    max_budget_usd: float | None = 2.0,
    model: str | None = None,
    permission_mode: PermissionMode | None = "bypassPermissions",
    setting_sources: list[SettingSource] | None = None,
    allowed_tools: Sequence[str] = (),
    system_prompt: str | SystemPromptPreset | SystemPromptFile | None = None,
    env: Mapping[str, str] | None = None,
    provider: str | None = None,
    mcp_servers: Mapping[str, McpServerConfig] | Path | None = None,
    session_id: str | None = None,
    resume: str | None = None,
    can_use_tool: CanUseTool | None = None,
    pre_tool_use_hooks: Sequence[HookCallback] = (),
    stderr: Callable[[str], None] | None = None,
    include_partial_messages: bool = False,
    replay_user_messages: bool = False,
    tools: Sequence[str] | None = None,
    cwd: Path | None = None,
    env_overrides: Mapping[str, str] | None = None,
    persist_session: bool = True,
) -> ClaudeAgentOptions:
    """Build ``ClaudeAgentOptions`` for a run in *project_dir*.

    Who routes the run is decided by *env*. Without one, the builder routes it
    to the project's configured provider: it resolves the provider env and the
    model and — for non-native (OpenAI-protocol) providers — starts the
    in-process translation proxy and repoints ``ANTHROPIC_BASE_URL`` at it. The
    proxy upstream comes from ``spec.upstream_base_url`` (the OpenAI root *with*
    its ``/v1``), NOT from ``env["ANTHROPIC_BASE_URL"]`` which the resolver
    strips of ``/v1`` for Claude Code; sourcing the upstream from the env var
    would forward to a ``/v1``-less ``…/chat/completions``. With an *env*, the
    caller has already routed the run: that env is used verbatim, nothing is read
    from the project's provider config, and ``model=None`` stays ``None`` so the
    CLI takes the model the env names.

    Every option left at its default produces the same options as a builder
    that knew only the first seven parameters.

    Args:
        project_dir: Path to an initialized OSPREY project; the agent's ``cwd``.
        disallowed_tools: Tool names forbidden at the SDK level (forwarded as
            ``--disallowedTools``; the architectural read-only guard).
        max_turns: Maximum agentic turns before the SDK stops a response;
            ``None`` sets no cap.
        max_budget_usd: Budget ceiling passed to the SDK (literal, not scaled);
            ``None`` sets no ceiling.
        model: Model id. When ``None``, the project's main model if the builder
            routes the run, else whatever model *env* names.
        permission_mode: SDK permission mode. ``"bypassPermissions"`` for the
            read-only headless path; ``None`` leaves the CLI's own default, under
            which *can_use_tool* is consulted.
        setting_sources: Which settings layers the SDK loads. ``None`` (the
            default) means the project's own ``.claude`` settings — its hooks,
            agents and permissions — which is right for every path that runs
            *as* the deployment. Pass ``[]`` for a run that must not adopt the
            target project's settings, such as a reviewer pointed at a project
            it is only reading.
        allowed_tools: Tool names the agent may use without asking.
        system_prompt: The agent's system prompt: a string, or an SDK preset or
            file reference.
        env: The complete environment for the agent process, when the caller
            has routed the run itself.
        provider: Overrides ``claude_code.provider`` while the builder routes
            the run — used by cross-provider sweeps.
        mcp_servers: MCP servers to load: a name → config mapping, or the path
            of an ``.mcp.json`` file — exactly those servers. ``None`` means
            the rendered ``.mcp.json`` when the project settings layer loads;
            no server otherwise. Every run is strict: no plugin, connector,
            user- or local-scope server loads beside the ones named here.
        session_id: The id to give a new transcript.
        resume: The id of an existing transcript to continue.
        can_use_tool: Callback the CLI asks before each tool use it has not been
            told to allow.
        pre_tool_use_hooks: Callbacks run before every tool use.
        stderr: Sink for each line the agent process writes to stderr.
        include_partial_messages: Stream text and reasoning as it is generated
            (``DeltaEvent`` records) ahead of each whole block.
        replay_user_messages: Have the CLI echo each prompt at the point where
            the agent takes it in (``PromptTakenEvent`` records).
        tools: The toolset the agent is offered; empty for none. ``None`` leaves
            the CLI's default set.
        cwd: The agent process's working directory, when it is not *project_dir*.
            Only the working directory: the config, provider, launcher and secrets
            still resolve from *project_dir*.
        env_overrides: Variables set over the finished environment, whoever routed
            the run; an empty string is set, not dropped. Unlike *env*, this leaves
            provider routing, the model and the proxy start as they were.
        persist_session: ``False`` writes no transcript (the CLI's
            :data:`NO_SESSION_PERSISTENCE_FLAG`). For tooling runs that share the
            operator's ``CLAUDE_CONFIG_DIR``: the record's transcript tailer reads
            every transcript under its ``projects/``, whatever the run's
            environment says, so a written one enters the record as one of the
            operator's sessions.

    Returns:
        Configured ``ClaudeAgentOptions`` ready to open a ``ClaudeSDKClient``.

    Raises:
        ImportError: When ``claude_agent_sdk`` is not installed.
        AgentCliUnavailableError: When no installed ``claude`` reports the
            version the project pins; nothing has been started.
        ValueError: When *env* and *provider* are both given, or *session_id*
            and *resume* are.
    """
    if not HAS_SDK:
        raise ImportError(
            "claude_agent_sdk is required to build agent options. "
            "Install it with: pip install claude-agent-sdk"
        )
    if env is not None and provider is not None:
        raise ValueError(
            "env and provider are exclusive: a caller that supplies env has already "
            "chosen the provider"
        )
    if session_id is not None and resume is not None:
        raise ValueError(
            "session_id and resume are exclusive: resume names the transcript to "
            "continue, so it already fixes the id"
        )

    # First, so a project whose Claude Code is not installed is refused before
    # anything is resolved or started for the run. Always a path: an unset one
    # sends the SDK to the binary bundled in its own package.
    cli_path = launcher.project_agent_cli_path(project_dir)
    if not isinstance(cli_path, str) or not os.path.isabs(cli_path):
        raise AgentCliUnavailableError(
            f"No Claude Code executable was resolved for {project_dir} (got {cli_path!r}), "
            "so the run was refused: without an absolute path the Agent SDK would run "
            "the copy bundled inside its own package."
        )
    # From the same resolution as the path, so the flag is judged against the
    # binary that runs; a build too old for it gets none (the resolver warns).
    thinking = launcher.project_thinking_display(project_dir)

    if env is not None:
        run_env = dict(env)
        resolved_model = model
    else:
        run_env = sdk_env(project_dir, provider=provider)
        resolved_model = (
            model if model is not None else resolve_default_model(project_dir, provider=provider)
        )
        spec = _resolve_project_spec(project_dir, provider=provider)
        if spec and spec.needs_proxy and spec.upstream_base_url:
            if not run_env.get(spec.auth_env_var):
                # A missing token otherwise surfaces only as an opaque proxy 401
                # mid-query; warn early naming the var and provider.
                logger.warning(
                    "Auth token %s missing for provider '%s' — proxied requests may "
                    "fail to authenticate (set the provider secret in the project .env)",
                    spec.auth_env_var,
                    spec.provider,
                )
            port = start_proxy_for(spec, run_env)
            run_env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"

    # Over the caller's environment as well as the routed one: the SDK overlays
    # this dict on the parent's, so the switch has to be in it to hold.
    run_env.update(TASK_TOOLS_ENV)
    if env_overrides is not None:
        run_env.update(env_overrides)

    sources: list[SettingSource] = ["project"] if setting_sources is None else list(setting_sources)
    run_mcp_servers: dict[str, McpServerConfig] | str
    if mcp_servers is None:
        # Absolute, because the SDK hands the path straight to the CLI. An explicit
        # config loads even when the project layer does not, so a run that skips
        # that layer gets no server rather than the project's.
        run_mcp_servers = str(project_dir / RENDERED_MCP_CONFIG) if "project" in sources else {}
    elif isinstance(mcp_servers, Path):
        run_mcp_servers = str(mcp_servers)
    else:
        run_mcp_servers = dict(mcp_servers)

    extra_args: dict[str, str | None] = {}
    if thinking.flag_allowed:
        extra_args["thinking-display"] = thinking.value
    if not persist_session:
        extra_args[NO_SESSION_PERSISTENCE_FLAG] = None
    if replay_user_messages:
        extra_args[REPLAY_USER_MESSAGES_FLAG] = None

    options = ClaudeAgentOptions(
        model=resolved_model,
        cwd=str(cwd if cwd is not None else project_dir),
        permission_mode=permission_mode,
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
        env=run_env,
        setting_sources=sources,
        mcp_servers=run_mcp_servers,
        strict_mcp_config=True,
        disallowed_tools=list(disallowed_tools),
        allowed_tools=list(allowed_tools),
        tools=list(tools) if tools is not None else None,
        system_prompt=system_prompt,
        session_id=session_id,
        resume=resume,
        can_use_tool=can_use_tool,
        stderr=stderr,
        cli_path=cli_path,
        include_partial_messages=include_partial_messages,
        extra_args=extra_args,
        max_buffer_size=SDK_MESSAGE_MAX_BYTES,
    )
    if pre_tool_use_hooks:
        options.hooks = {"PreToolUse": [HookMatcher(matcher=None, hooks=list(pre_tool_use_hooks))]}
    return options


def _absorb_message(
    message: object,
    workflow: SDKWorkflowResult,
    pending_tools: dict[str, ToolTrace],
) -> None:
    """Fold one message of a response stream into *workflow*.

    System messages and the result message are kept as they arrived; every
    other message goes through :func:`~osprey.agent_runner.events.translate_message`
    and its records are folded in by :func:`_record_event`.

    Args:
        message: One message from the SDK's response stream.
        workflow: Result accumulator.
        pending_tools: ``tool_use_id`` → the trace awaiting its result, shared
            across the messages of one response stream.
    """
    if isinstance(message, SystemMessage):
        workflow.system_messages.append(message)
    elif isinstance(message, ResultMessage):
        workflow.result = message
    else:
        for event in translate_message(message):
            _record_event(event, workflow.text_blocks, workflow.tool_traces, pending_tools)


async def _send_turn(
    client: ClaudeSDKClient,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    message_id: str | None = None,
) -> None:
    """Send one user turn on *client*.

    A string is sent as the turn's text. A sequence of content blocks (text,
    images, …) is sent as the content of a single user message. *message_id*
    is the uuid the message goes out under: the CLI echoes it when the agent
    takes the message in, and it names the message to :func:`_withdraw_prompt`.
    """
    if isinstance(prompt, str) and message_id is None:
        await client.query(prompt)
        return

    content = prompt if isinstance(prompt, str) else list(prompt)
    message: dict[str, Any] = {"type": "user", "message": {"role": "user", "content": content}}
    if message_id is not None:
        message["parent_tool_use_id"] = None
        message["uuid"] = message_id

    async def _one_user_message() -> AsyncIterator[dict[str, Any]]:
        yield message

    await client.query(_one_user_message())


async def _withdraw_prompt(client: ClaudeSDKClient, message_id: str) -> bool:
    """Take a prompt the agent has not taken in yet back out of the CLI's queue.

    The SDK has no method for the CLI's ``cancel_async_message`` control
    request, so it is sent on the client's control channel directly.

    Returns:
        True when the CLI dropped the prompt; False when it was no longer
        waiting (the agent has it, or the CLI never held it).
    """
    query = getattr(client, "_query", None)
    if query is None:
        return False
    response = await query._send_control_request(
        {"subtype": "cancel_async_message", "message_uuid": message_id}
    )
    return bool(isinstance(response, dict) and response.get("cancelled"))


# ---------------------------------------------------------------------------
# MCP readiness barrier + instrumentation
# ---------------------------------------------------------------------------
#
# OSPREY MCP servers register ASYNCHRONOUSLY: each stdio subprocess imports the
# framework and primes its config before it can finish the MCP handshake, so a
# declared server connects ~1.5–2s after the CLI launches on an idle machine —
# and the nine servers of a full deployment come up one after another, CPU-bound,
# so the last one lands several seconds later still. On a loaded host (a cold
# two-CPU CI runner starting several sessions at once) that tail stretches past
# a naive "give it a few seconds" wait.
#
# The CLI fixes a session's MCP toolset when the FIRST turn is sent and does not
# revisit it: a server that connects later never contributes its tools to that
# session (measured — a workspace server connecting 11s after the first turn
# left the agent calling its tool by exact name and being told no such tool
# exists, seven turns later). So a turn fired before the servers it needs are
# connected does not merely start slow; it runs the whole session without those
# tools, the agent improvises, and the run is scored as a model give-up when it
# was a cold start. That cannot be told apart from a genuine model give-up from
# the persisted transcript, which does not record MCP status.
#
# Both problems are solved with the SDK's own ``ClaudeSDKClient.get_mcp_status()``:
#   * READINESS — poll it until every expected server is terminal (``connected``,
#     or ``failed`` — a server the CLI has given up on will not connect later)
#     before sending the prompt, so every agent gets the toolset it can get (the
#     harness-enforced equivalent of the CLI's ``WaitForMcpServers`` tool,
#     independent of whether the model thinks to call it).
#   * INSTRUMENTATION — hand back the final snapshot so a missing tool is provably
#     INFRA (server never registered) vs MODEL (tool was there, agent ignored it).

# The ceiling only ever costs a run on a host where a server is still pending —
# the barrier returns the moment every expected server is terminal. It is sized
# for a cold, oversubscribed CI runner, not for the idle-machine ~2s, because
# starting early forfeits the late servers for the whole session (see above).
# Callers that spawn the CLI should hand the same figure to the CLI's own
# ``MCP_TIMEOUT`` (its stdio-startup limit, 30s by default), or the CLI marks a
# slow server failed before this barrier would have seen it connect.
#
# The variable is ``OSPREY_MCP_READY_TIMEOUT``. It is a HOST property — how long
# this machine takes to start the servers a deployment declares — not a
# deployment one, which is why it is an environment variable and not a config
# key; the dispatch worker takes its own budgets from container env for the
# same reason. It gates production ``osprey query`` as much as it gates a test,
# which is what the old ``OSPREY_E2E_`` spelling denied. That spelling is still
# read, so a host that sets it keeps working; it goes after one release.
MCP_READY_TIMEOUT_ENV = "OSPREY_MCP_READY_TIMEOUT"
_LEGACY_MCP_READY_TIMEOUT_ENV = "OSPREY_E2E_MCP_READY_TIMEOUT"
_MCP_READY_TIMEOUT_DEFAULT_S = 90.0


def _mcp_ready_timeout_from_env(environ: Mapping[str, str]) -> float:
    """The readiness ceiling an environment declares, in seconds.

    Args:
        environ: The environment to read, ``os.environ`` in production.

    Returns:
        The new name's value, else the legacy one's, else the default. An
        unparseable value raises rather than falling back: a host that meant to
        widen the budget and typed it wrong should hear about it at import,
        not run every session on a ceiling it did not choose.
    """
    declared = environ.get(MCP_READY_TIMEOUT_ENV) or environ.get(_LEGACY_MCP_READY_TIMEOUT_ENV)
    return float(declared) if declared else _MCP_READY_TIMEOUT_DEFAULT_S


MCP_READY_TIMEOUT_S = _mcp_ready_timeout_from_env(os.environ)
_MCP_READY_TIMEOUT_S = MCP_READY_TIMEOUT_S
_MCP_READY_POLL_S = 0.3

# ``get_mcp_status()`` statuses that will not change without a reconnect. The
# barrier stops waiting once every expected server reports one of these.
# ``needs-auth`` is the SDK's own literal for a server that answered but would
# not admit this run: the credential it wants is not one the barrier can supply
# by waiting. A URL server whose credential is held elsewhere — the terminal's
# panel proxy holds the dispatcher bearer, so a render carrying the
# ``event_dispatcher`` entry outside a web-terminal session has none — reports
# it at startup, and the run must reach its first turn rather than spend the
# whole readiness budget on a server that was never going to register.
_MCP_TERMINAL_STATUSES = frozenset({"connected", "failed", "needs-auth"})


def _presents_panel_token(entry: Any) -> bool:
    """Whether a rendered ``.mcp.json`` entry authenticates with the panel token."""
    from osprey.registry.mcp import PANEL_TOKEN_ENV_NAME

    headers = entry.get("headers") if isinstance(entry, dict) else None
    if not isinstance(headers, dict):
        return False
    placeholder = f"${{{PANEL_TOKEN_ENV_NAME}"
    return any(isinstance(value, str) and placeholder in value for value in headers.values())


def expected_mcp_servers(project_dir: Path) -> set[str]:
    """The MCP server names a project declares in ``.mcp.json`` — the set the
    readiness barrier waits for. Returns an empty set if the file is unreadable.

    A server whose rendered headers present the panel token is left out while
    this process holds no such token. Only a web terminal mints one, so outside
    a terminal session the entry sends an empty bearer to a route that is not
    there, and it can never register — the barrier would spend its whole
    budget, and then fail the run, on a server the session was never going to
    have.
    """
    from osprey.registry.mcp import PANEL_TOKEN_ENV_NAME

    try:
        cfg = json.loads((project_dir / RENDERED_MCP_CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    servers = cfg.get("mcpServers", {})
    if os.environ.get(PANEL_TOKEN_ENV_NAME):
        return set(servers.keys())
    return {name for name, entry in servers.items() if not _presents_panel_token(entry)}


async def await_mcp_ready(
    client: ClaudeSDKClient,
    expected: set[str],
    *,
    timeout_s: float = _MCP_READY_TIMEOUT_S,
    poll_s: float = _MCP_READY_POLL_S,
) -> list[Any]:
    """Poll ``get_mcp_status()`` until every server in *expected* is terminal —
    ``connected``, ``failed`` or ``needs-auth`` — or *timeout_s* elapses, then
    return the final snapshot.

    A ``failed`` server is one the CLI has given up on (spawn error, or its own
    startup limit — ``MCP_TIMEOUT`` — expired); a ``needs-auth`` one answered
    but refused the credential this run presented. Neither will connect later,
    so waiting for it only delays the run. Both stay in the snapshot with their
    ``error`` so the caller can name them.

    Resilient to ``get_mcp_status()`` raising early in startup (before the stream
    is live). Never raises: on timeout it returns the last snapshot seen so the
    caller can record a genuine registration failure rather than masking it.
    """
    deadline = time.monotonic() + timeout_s
    servers: list[Any] = []
    while True:
        try:
            status = await client.get_mcp_status()
            servers = status.get("mcpServers", []) if isinstance(status, dict) else (status or [])
        except Exception:  # status not queryable yet; keep polling
            servers = servers or []
        if expected:
            terminal = {s.get("name") for s in servers if s.get("status") in _MCP_TERMINAL_STATUSES}
            if expected <= terminal:
                return servers
        if time.monotonic() >= deadline:
            return servers
        await asyncio.sleep(poll_s)


def mcp_servers_connected(servers: list[Any]) -> set[str]:
    """Names of the servers a ``get_mcp_status()`` snapshot reports ``connected``."""
    return {s.get("name") for s in servers if s.get("status") == "connected"}


def mcp_snapshot_summary(servers: list[Any]) -> list[dict[str, Any]]:
    """Compact, JSON-friendly form of a ``get_mcp_status()`` snapshot.

    One entry per server: ``name``, ``status``, the number of ``tools`` it
    registered, and its ``error`` (``None`` unless the CLI reported one). This
    is what a run record persists so a missing tool can be read off the record
    as INFRA (server not connected) or MODEL (tool registered, agent ignored it).
    """
    summary = []
    for s in servers:
        tools = s.get("tools") or []
        summary.append(
            {
                "name": s.get("name"),
                "status": s.get("status"),
                "tools": len(tools) if isinstance(tools, list) else 0,
                "error": s.get("error"),
            }
        )
    return summary


async def _ready_mcp(
    client: ClaudeSDKClient,
    project_dir: Path,
    *,
    await_mcp_servers: Collection[str] | None,
    require_mcp_servers: Collection[str] = (),
    on_mcp_status: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Hold the first turn until the expected MCP servers are terminal.

    The expected set is the project's declared servers when *await_mcp_servers*
    is ``None``, else exactly the names given. An empty set skips the barrier:
    an empty expectation can never be satisfied, so polling it only delays the
    run to the readiness deadline.

    Once the barrier ends, *on_mcp_status* receives the snapshot, and only then
    is the outcome judged. An expected server that is not connected refuses the
    run when *require_mcp_servers* names it — the agent's toolset is fixed at
    its first turn, so a run started without a server it requires would run
    without its tools — and is logged otherwise. A required server that is not
    expected is never waited for, so it is not refused.

    Args:
        client: An open ``ClaudeSDKClient``, before its first turn.
        project_dir: The project whose ``.mcp.json`` declares the servers.
        await_mcp_servers: The servers to wait for; ``None`` for the declared
            ones.
        require_mcp_servers: The servers without which the run is refused.
        on_mcp_status: Receives the snapshot the barrier ended on.

    Returns:
        That snapshot; ``[]`` when the barrier was skipped.

    Raises:
        McpNotReadyError: When a required, expected server is not connected.
    """
    expected = (
        expected_mcp_servers(project_dir) if await_mcp_servers is None else set(await_mcp_servers)
    )
    if not expected:
        logger.debug("No MCP servers expected for %s; skipping readiness barrier", project_dir)
        if on_mcp_status is not None:
            on_mcp_status([])
        return []

    servers: list[dict[str, Any]] = await await_mcp_ready(client, expected)
    if on_mcp_status is not None:
        on_mcp_status(servers)

    connected = mcp_servers_connected(servers)
    missing = expected - connected
    missing_required = sorted(missing & set(require_mcp_servers))
    if missing_required:
        by_name = {s.get("name"): s for s in servers}

        def _describe(name: str) -> str:
            entry = by_name.get(name) or {}
            status = entry.get("status") or "not reported"
            error = entry.get("error")
            return f"{name} ({status}: {error})" if error else f"{name} ({status})"

        detail = ", ".join(_describe(name) for name in missing_required)
        raise McpNotReadyError(
            f"MCP server(s) this run requires were not connected within "
            f"{MCP_READY_TIMEOUT_S:.0f}s of agent start: {detail}. The agent's toolset "
            "is fixed at its first turn, so the run was refused rather than started "
            "without them.",
            servers=servers,
            missing=sorted(missing),
        )
    if missing:
        logger.warning(
            "MCP servers not connected before first turn: %s (expected %s) — their "
            "tools will be absent for this run",
            sorted(missing),
            sorted(expected),
        )
    else:
        logger.info("MCP ready before first turn: %s", sorted(connected))
    return servers
