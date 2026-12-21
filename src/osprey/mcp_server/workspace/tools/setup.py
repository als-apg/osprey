"""MCP tools: setup_inspect and setup_patch.

Diagnostic tools for inspecting and modifying OSPREY agent configuration.
Used by the /setup-mode skill to help operators troubleshoot setup issues.
"""

import enum
import json
import logging
import os
import re
from pathlib import Path
from typing import NoReturn

import yaml
from fastmcp.exceptions import ToolError

from osprey.cli.profile_conventions import RESERVED_PATH_CHANNELS, is_protected_key
from osprey.interfaces.web_terminal.ownership import is_container_render
from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.mcp_server.workspace.server import mcp
from osprey_connectors.workspace import (
    agent_data_base_dir,
    anchored_path,
    load_osprey_config,
    repo_root_for_config,
    resolve_config_path,
)

logger = logging.getLogger("osprey.mcp_server.tools.setup")

# Keys whose values should be masked in environment output
_SENSITIVE_PATTERNS = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)

# How a key name is read for secrets: split on separators and on camel-case
# boundaries, then match a component against the vocabularies below. A
# component counts when it IS one of the words or ENDS with one, so `APIKEY`
# and `adminpassword` name their secret while `keyword`, `keystore` and
# `keyfile` do not --- there the word is a prefix modifying another noun.
_KEY_WORD_SPLIT = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])")

# Words that name a credential and nothing else. A value under one of these is
# never a quantity or a flag, so a number or a boolean there is masked too.
_CREDENTIAL_WORDS = frozenset({"password", "passwords", "secret", "secrets"})

# Words that name a credential in most keys and a quantity in some
# (`max_tokens`, `claims_in_id_token`), so only a string under one is masked.
_SECRET_BEARING_WORDS = frozenset({"key", "keys", "token", "tokens"})

# What a masked value reads as.
_MASK = "***"

# Files that setup_patch is allowed to modify
_PATCHABLE_FILES = {"config.yml", ".mcp.json"}

# Changes that take effect without restarting the MCP server
_HOT_CHANGE_PATHS = {
    "config.yml": {
        "control_system.limits_checking.enabled",
        "control_system.limits_checking.mode",
    },
}

# Key paths reported to the activity feed with a safety marker
_SAFETY_KEY_PREFIX = "control_system."

# The `error_type` a protected-key refusal carries on the wire, and the `reason`
# recorded beside it in the `setup_patch` ledger. One constant because the two
# are read together: an operator who finds a refusal in the audit log looks for
# the error the agent reported, and two spellings would make them look unrelated.
_PROTECTED_KEY_REASON = "protected_key"

# What a refusal says when the file it was handed is patchable but the key is
# not in the table above — every `_PATCHABLE_FILES` entry has a reserved channel,
# so this is a guard against the tables drifting apart, not an expected answer.
_UNKNOWN_CHANNEL = "the build profile this project was rendered from"

# Cold keys whose generic "restart the MCP server" note leaves out something the
# operator needs. `control_system.writes` is enforced at three layers and only the hook
# layer re-reads config per call, so a patch alone leaves writes denied. The
# `target_switch.*` keys and `control_system.type` are cold for the same reason:
# the controls server reads them through a config it caches at launch. Their
# notes also point at the run-time switch, so nobody rebuilds to change target.
_COLD_CHANGE_NOTES = {
    "config.yml": {
        "control_system.writes": (
            "cold — the PreToolUse hook re-reads this immediately, but the connector "
            "caches it at launch and the enforced `permissions.deny` list is not "
            "regenerated. Run `osprey build` and restart the agent, or writes "
            "stay blocked."
        ),
        "control_system.type": (
            "cold — requires an MCP server restart (start a new agent session). "
            "To change control target for the session instead, use the "
            "`control_target_set` tool: it switches live/virtual at run time and "
            "asks for approval first. Do not rebuild to switch target."
        ),
        "control_system.target_switch.drain_timeout_s": (
            "cold — the controls server reads this when a switch drains in-flight "
            "work, through the config it cached at launch, so a patch does not "
            "change the switch you are about to run. Restart the MCP server "
            "(start a new agent session) to pick up the new value. The switch "
            "itself is the `control_target_set` tool, not a config change."
        ),
        "control_system.target_switch.probe_timeout_s": (
            "cold — the controls server reads this when a switch probes the new "
            "connection, through the config it cached at launch, so a patch does "
            "not change the switch you are about to run. Restart the MCP server "
            "(start a new agent session) to pick up the new value. The switch "
            "itself is the `control_target_set` tool, not a config change."
        ),
        "control_system.target_switch.probe_interval_s": (
            "cold — the target prober reads its interval once, when the controls "
            "server starts. Restart the MCP server (start a new agent session) to "
            "pick up the new value. The switch itself is the `control_target_set` "
            "tool, not a config change."
        ),
        "control_system.target_switch.live_gateway_acknowledged": (
            "cold — this is the operator's deliberate statement that the live "
            "gateway named here is the real machine. The controls server reads it "
            "through the config it cached at launch, so restart the MCP server "
            "(start a new agent session) before the live target counts as "
            "switchable by `control_target_set`."
        ),
    },
}


class _Masking(enum.IntEnum):
    """How much of a value a key name makes secret.

    Ordered, and compared with ``max``: a node inherits the strongest level any
    key above it carries, so a subtree can only become more masked as the walk
    descends into it.
    """

    NOTHING = 0
    STRINGS = 1
    EVERY_SCALAR = 2


def _names_one_of(word: str, vocabulary: frozenset[str]) -> bool:
    """Whether *word* is one of *vocabulary* or is a compound ending in one."""
    return word in vocabulary or any(word.endswith(entry) for entry in vocabulary)


def _masking_for_key(key: str) -> _Masking:
    """How much a value found under *key* is masked, by the key's own name.

    Args:
        key: A mapping key from the document being walked.

    Returns:
        The level *key* carries on its own, before anything it inherits.
    """
    level = _Masking.NOTHING
    for raw in _KEY_WORD_SPLIT.split(key):
        if not raw:
            continue
        word = raw.lower()
        if _names_one_of(word, _CREDENTIAL_WORDS):
            return _Masking.EVERY_SCALAR
        if _names_one_of(word, _SECRET_BEARING_WORDS):
            level = _Masking.STRINGS
    return level


def _mask_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of env vars with sensitive values replaced by '***'.

    Keyed on the substring rule rather than on :func:`_masking_for_key`,
    because here the key IS the variable: a name that mentions a secret at all
    names a value that holds one. A document key can instead name the variable
    (``password_env``) or name a module (``keyword``), which is the distinction
    the word rule draws.
    """
    masked = {}
    for key, value in env.items():
        if _SENSITIVE_PATTERNS.search(key):
            masked[key] = "***"
        else:
            masked[key] = value
    return masked


def _mask_document(
    value: object, key: str | None = None, masking: _Masking = _Masking.NOTHING
) -> object:
    """Return *value* with literal secrets under sensitive key names masked.

    Walks a parsed document --- the config, the ``.mcp.json`` blob --- and
    masks the literals a key name makes secret. A key that names a secret makes
    its whole value secret: the level is inherited by everything beneath it, so
    a literal nested under ``api_key`` is masked by that key however deep it
    sits, through mappings and sequences alike. A masked subtree keeps its
    shape and loses only its leaves, because the names inside it say what is
    configured while the values are the secret.

    A ``${VAR}`` placeholder survives: it names the variable a secret comes
    from, which is the diagnostic, not the secret. So does ``None``, which says
    the key is unset, and an empty string, which says the same.

    This is the second line, not the first. The document reported here is the
    UNEXPANDED one, so a well-formed deployment has nothing but placeholders
    under those keys already; this catches a secret somebody typed straight
    into ``config.yml`` or ``.mcp.json``.

    Args:
        value: The node being walked.
        key: The mapping key *value* was found under, or None at the root and
            for sequence elements, whose level comes from *masking*.
        masking: The level inherited from the keys above *value*.

    Returns:
        The masked copy.
    """
    here: _Masking = masking if key is None else max(masking, _masking_for_key(key))
    if isinstance(value, dict):
        return {k: _mask_document(v, str(k), here) for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_document(item, None, here) for item in value]
    if isinstance(value, str):
        if here >= _Masking.STRINGS and value and "${" not in value:
            return _MASK
        return value
    if here >= _Masking.EVERY_SCALAR and value is not None:
        return _MASK
    return value


def _unexpanded_config(config_path: Path) -> dict:
    """The config document with its ``${VAR}`` placeholders still in place.

    ``load_osprey_config`` returns the EXPANDED document — every placeholder
    replaced by the value the environment holds — which is the right input for
    resolving a path and the wrong thing to hand back to an agent transcript.
    The unexpanded copy is the better diagnostic anyway: it shows which
    variable each key references, and the environment section beside it already
    reports whether that variable is set.

    Falls back to a plain YAML read of the same file, which is unexpanded by
    construction, so no failure here can turn into an expanded document.

    Args:
        config_path: The config.yml this deployment resolved.

    Returns:
        The unexpanded document, or an empty dict when it cannot be read.
    """
    try:
        from osprey_connectors.config import get_config_builder

        return get_config_builder(config_path=str(config_path)).get_unexpanded_config()
    except Exception:
        logger.warning("Could not load %s through ConfigBuilder; reading it as YAML", config_path)

    try:
        return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        logger.warning("Could not read %s", config_path)
        return {}


def _read_json_file(path: Path) -> dict | list | None:
    """Read and parse a JSON file, returning None if missing or invalid."""
    if not path.exists():
        return None
    try:
        document: dict | list = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return document


def _list_files_in(directory: Path) -> list[str]:
    """List file names in a directory, returning empty list if missing."""
    if not directory.is_dir():
        return []
    return sorted(f.name for f in directory.iterdir() if f.is_file())


def _list_dirs_in(directory: Path) -> list[str]:
    """List subdirectory names in a directory, returning empty list if missing."""
    if not directory.is_dir():
        return []
    return sorted(d.name for d in directory.iterdir() if d.is_dir())


@mcp.tool()
async def setup_inspect() -> str:
    """Inspect OSPREY agent configuration.

    Returns a comprehensive JSON snapshot of the current agent configuration
    including config.yml, MCP servers, settings, hooks, the instruction pieces
    the build placed for this login, agents, skills,
    environment variables, and workspace structure.

    The config is reported UNEXPANDED --- ``${VAR}`` placeholders intact ---
    so a resolved secret never reaches the transcript. On top of that, a key
    that names a secret --- key, token, secret or password --- masks every
    literal beneath it in the config and in ``.mcp.json``. Environment
    variables are masked by the same names.

    Returns:
        JSON object with all configuration sections.
    """
    try:
        config_path = resolve_config_path()
        project_root = config_path.parent
        claude_dir = project_root / ".claude"

        # Config. Two copies with two jobs: the expanded one resolves the
        # agent-data path below and is never reported; the unexpanded one is
        # what the caller sees.
        config = load_osprey_config()
        reported_config = _mask_document(_unexpanded_config(config_path))

        # MCP servers (.mcp.json)
        mcp_servers = _mask_document(_read_json_file(project_root / ".mcp.json"))

        # Settings (.claude/settings.json)
        settings = _read_json_file(claude_dir / "settings.json")

        # Hooks (extracted from settings)
        hooks = settings.get("hooks", {}) if isinstance(settings, dict) else {}

        # Instruction pieces: what the build placed for this login, by name,
        # from the pieces record at the render root. Empty without a build.
        # Of the people's own texts the render holds, only this login's.
        from osprey.cli.build_persistence import read_pieces_record
        from osprey.cli.templates.person_text import shown_to

        record = read_pieces_record(project_root) or {}
        login = os.environ.get("OSPREY_TERMINAL_USER")
        instructions = sorted(
            row["name"]
            for row in record.get("pieces", [])
            if isinstance(row, dict)
            and row.get("present")
            and isinstance(row.get("name"), str)
            and shown_to(str(row.get("owner") or ""), login)
        )

        # Agents
        agents_dir = claude_dir / "agents"
        agents = _list_files_in(agents_dir)

        # Skills
        skills_dir = claude_dir / "skills"
        skills = _list_dirs_in(skills_dir)

        # Environment (OSPREY-related vars only, masked)
        osprey_env = {k: v for k, v in os.environ.items() if k.startswith(("OSPREY_", "CLAUDE_"))}
        masked_env = _mask_env(osprey_env)

        # Workspace. The agent-data root is durable state and lives under the
        # deployment REPO root, not beside the render `project_root` points at —
        # so resolve it from the config's own `agent_data.base_dir` anchored on
        # the repo, the same derivation every writer uses.
        ws_dir = anchored_path(agent_data_base_dir(config), repo_root_for_config(config_path))
        workspace = {
            "exists": ws_dir.is_dir(),
            "subdirs": _list_dirs_in(ws_dir) if ws_dir.is_dir() else [],
        }

        return json.dumps(
            {
                "config": reported_config,
                "mcp_servers": mcp_servers,
                "settings": settings,
                "hooks": hooks,
                "instructions": instructions,
                "agents": agents,
                "skills": skills,
                "environment": masked_env,
                "workspace": workspace,
                "project_root": str(project_root),
            },
            indent=2,
        )

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("setup_inspect failed")
        return make_error(
            "internal_error",
            f"Failed to inspect configuration: {exc}",
            ["Check that config.yml exists and is readable."],
        )


def _validate_key_path(key_path: str) -> str | None:
    """Validate a dot-notation key path. Returns error message or None."""
    if not key_path:
        return "key_path must not be empty"
    if ".." in key_path:
        return "key_path must not contain '..'"
    if key_path.startswith(("/", "~")):
        return "key_path must not be an absolute path"
    # Only allow alphanumeric, dots, underscores, hyphens
    if not re.match(r"^[a-zA-Z0-9_.][a-zA-Z0-9_.\-]*$", key_path):
        return "key_path contains invalid characters"
    return None


def _classify_change(file: str, key_path: str) -> str:
    """Classify whether a config change is hot (live) or cold (requires restart)."""
    hot_paths = _HOT_CHANGE_PATHS.get(file, set())
    if key_path in hot_paths:
        return "hot — takes effect immediately (hooks re-read config on each call)"
    specific_note = _COLD_CHANGE_NOTES.get(file, {}).get(key_path)
    if specific_note:
        return specific_note
    return "cold — requires an MCP server restart (start a new agent session)"


def _activity_detail(file: str, key_path: str, *, blocked: bool = False) -> str:
    """Describe a patch for the activity feed — file and key only, never values.

    Config values are secrets: ``.mcp.json`` carries API keys and tokens, and
    the activity buffer is persistent and served over HTTP, so neither the old
    nor the new value may appear here. That exclusion is why the refusal path
    composes its detail here too rather than formatting its own: one function
    decides what may reach the feed, whether the patch landed or was refused.

    ``control_system.*`` paths get a marker so a safety-relevant change is
    distinguishable at a glance; the prefix match is exact-case, like the
    hot/cold lookups in :func:`_classify_change`. A refused patch carries no
    such marker — it is already the loudest line in the feed, and a second
    qualifier in front of it would only bury the file and key.

    Args:
        file: Target file name, already validated against ``_PATCHABLE_FILES``.
        key_path: Dot-notation path that was patched, or attempted.
        blocked: True when the patch was refused rather than applied.

    Returns:
        Feed detail string naming the file and key path.
    """
    label = f"{file}: {key_path}"
    if blocked:
        return f"BLOCKED a protected config key — {label}"
    if key_path.startswith(_SAFETY_KEY_PREFIX):
        return f"safety config — {label}"
    return label


async def _notify_patch(file: str, key_path: str) -> None:
    """Report an applied patch to the Web Terminal activity feed.

    Call only once the file has been rewritten — every refusal in
    :func:`setup_patch` raises out of ``make_error`` before reaching the call
    site, so nothing is reported here for a patch that did not land. The one
    refusal that *is* reported reports itself, from
    :func:`_refuse_protected_key`, and says so in its detail.

    Args:
        file: Target file name.
        key_path: Dot-notation path that was patched.
    """
    await notify_agent_activity_async(
        "setup_patch", "config", detail=_activity_detail(file, key_path)
    )


async def _refuse_protected_key(file: str, key_path: str) -> NoReturn:
    """Record, report, and then refuse a patch aimed at a protected key.

    Ordering is the readonly gate's, for the same reason
    (:func:`osprey.mcp_server.python_executor.tools._execution_gates.record_and_alert_refusal`):
    the durable record is written before the alert, so a CLI-only session —
    where the emit reaches nothing — still leaves the attempt on disk.

    Both reporting steps are guarded, and the refusal itself sits outside the
    guards. Reporting is best-effort; refusing is not. An unwritable audit zone
    or an unreachable Web Terminal must degrade the trail, never turn the
    refusal into the ``internal_error`` that :func:`setup_patch`'s outer handler
    would otherwise produce — an error that reads like the tool malfunctioned is
    exactly the shape a caller could mistake for a gate that failed open.

    Args:
        file: Target file name, already validated against ``_PATCHABLE_FILES``.
        key_path: Dot-notation path the caller tried to set.

    Raises:
        ToolError: Always — carrying the ``protected_key`` envelope.
    """
    channel = RESERVED_PATH_CHANNELS.get(file, _UNKNOWN_CHANNEL)

    try:
        from osprey.audit.protected import SURFACE_SETUP_PATCH, record_protected_refusal

        record_protected_refusal(
            surface=SURFACE_SETUP_PATCH,
            target_file=file,
            key_or_path=key_path,
            channel=channel,
            reason=_PROTECTED_KEY_REASON,
        )
    except Exception:
        logger.warning("Could not record the protected-key refusal for audit", exc_info=True)

    try:
        await notify_agent_activity_async(
            "setup_patch", "config", detail=_activity_detail(file, key_path, blocked=True)
        )
    except Exception:
        logger.warning("Could not report the protected-key refusal to the feed", exc_info=True)

    make_error(
        _PROTECTED_KEY_REASON,
        f"`{key_path}` is a protected key in {file}: it is part of the safety "
        f"surface this agent runs under, so no agent-side writer may set it. "
        f"{file} is unchanged. The change belongs to {channel} — make it there, "
        f"then re-run `osprey build` to re-render the project.",
        [
            f"Edit {channel}, then re-run `osprey build` and start a new agent session.",
            "Ask the operator to make this change — it is outside what an agent may set.",
            f"`setup_inspect` still reports the current value of `{key_path}`.",
        ],
    )


def _set_nested(data: dict, keys: list[str], value) -> None:
    """Set a value in a nested dict using a list of keys."""
    for key in keys[:-1]:
        if key not in data or not isinstance(data[key], dict):
            data[key] = {}
        data = data[key]
    data[keys[-1]] = value


def _get_nested(data: dict, keys: list[str], default=None):
    """Get a value from a nested dict using a list of keys."""
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return default
        data = data[key]
    return data


@mcp.tool()
async def setup_patch(file: str, key_path: str, value: str) -> str:
    """Modify an OSPREY configuration file.

    Patches a single key in config.yml or .mcp.json using dot-notation paths.
    Values are YAML-parsed for automatic type conversion (e.g., "true" becomes
    boolean True, "42" becomes integer 42).

    Only config.yml and .mcp.json are allowed targets. YAML files preserve
    formatting via ruamel.yaml round-trip mode.

    Inside a container render the tool refuses before reading anything: the
    image leaves its render root-owned, so the only place a setting can change
    is the deployment's own files, followed by a rebuild.

    Args:
        file: Target file — must be "config.yml" or ".mcp.json".
        key_path: Dot-notation path to the key (e.g., "claude_code.effort").
        value: New value as a string (YAML-parsed for type conversion).

    Returns:
        JSON with before/after values and hot/cold change classification.
    """
    try:
        if is_container_render():
            return make_error(
                "container_render",
                "This deployment runs from a container image, so its settings "
                "cannot be changed here; change them in the deployment's files "
                "and rebuild the image.",
            )

        # Validate file whitelist
        if file not in _PATCHABLE_FILES:
            return make_error(
                "validation_error",
                f"File '{file}' is not patchable. Allowed: {sorted(_PATCHABLE_FILES)}",
                ["Only config.yml and .mcp.json can be patched."],
            )

        # Validate key_path
        key_error = _validate_key_path(key_path)
        if key_error:
            return make_error(
                "validation_error",
                f"Invalid key_path: {key_error}",
                ["Use dot-notation like 'claude_code.effort'."],
            )

        # The protected set is consulted here — after the key path is known to be
        # a key path at all, and before anything on disk is touched. Deliberately
        # ahead of the project-root resolution and the existence check below: what
        # makes a key protected is the key, so the answer must not depend on
        # whether the render happens to exist or parse. A gate placed after those
        # would answer `not_found` for a protected key on an unbuilt render, which
        # is both a file-existence oracle and a refusal that reads like a
        # different problem. Dotted matching (rather than the segment API) is the
        # exact semantics of this tool: `key_path` is applied by splitting on
        # dots, so what is matched is precisely what would be written.
        if is_protected_key(file, key_path):
            await _refuse_protected_key(file, key_path)

        project_root = resolve_config_path().parent
        file_path = project_root / file

        if not file_path.exists():
            return make_error(
                "not_found",
                f"File not found: {file}",
                [f"Create {file} first, or run `osprey build`."],
            )

        keys = key_path.split(".")

        # Parse value using YAML for type conversion
        import yaml as pyyaml

        parsed_value = pyyaml.safe_load(value)

        if file.endswith(".json"):
            # JSON file — standard json
            data = json.loads(file_path.read_text(encoding="utf-8"))
            before = _get_nested(data, keys)
            _set_nested(data, keys, parsed_value)
            file_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        else:
            # YAML file — ruamel.yaml round-trip mode
            from ruamel.yaml import YAML

            ryaml = YAML()
            ryaml.preserve_quotes = True
            with open(file_path, encoding="utf-8") as f:
                data = ryaml.load(f)
            if data is None:
                data = {}

            before = _get_nested(data, keys)
            _set_nested(data, keys, parsed_value)

            with open(file_path, "w", encoding="utf-8") as f:
                ryaml.dump(data, f)

        await _notify_patch(file, key_path)

        note = _classify_change(file, key_path)

        return json.dumps(
            {
                "file": file,
                "key_path": key_path,
                "before": before,
                "after": parsed_value,
                "note": note,
            },
            indent=2,
            default=str,
        )

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("setup_patch failed")
        return make_error(
            "internal_error",
            f"Failed to patch {file}: {exc}",
            ["Check that the file is valid YAML/JSON."],
        )
