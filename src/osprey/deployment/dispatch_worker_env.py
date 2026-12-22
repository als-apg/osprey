"""The dispatch worker's env file: an allow-list generated from the env chain.

A dispatch worker runs an agent headless, so whatever its container is handed
the agent can read. It is therefore never handed the deployment's env chain
(``.env.shared`` and ``.env``), which holds every secret of the deployment —
the forge tokens of the services whose job is the forge among them. It reads
one generated file instead, at the repo root beside the agent record's login
files, mode 0600::

    .env.dispatch-worker

What earns a line is decided on the worker's own render config (the tier's
render when the worker runs at a tier, otherwise the deployment's render):

- what a web terminal on that render is entitled to — the whole
  :func:`~osprey.deployment.web_terminals.env_production.render_runtime_subset`
  and the per-render grants (dispatcher bearer, ARIEL and graph-store
  passwords, the archiver's and channel directory's credential variables, each
  lane's launch token), read through the same predicates the web-terminal
  render uses;
- every variable a ``${NAME}`` or ``${NAME:-default}`` reference anywhere in a
  string value of the render's ``config.yml``, ``.mcp.json`` or Claude Code
  settings names (``EPICS_CA_ADDR_LIST``, a DSN's embedded password);
- the worker's own knobs, ``DISPATCH_*`` and ``RETENTION_DAYS``.

Never: a forge variable (``CHANGE_PROPOSALS_*``, ``PANEL_BUILDER_*``), a proxy
variable (the per-invocation proxy override sets both spellings and the
service-name ``NO_PROXY`` on every service), and no launch token through a
reference — a launch token arms hardware, so only its predicate grants it.

A referenced variable the chain does not set is copied by no one. Where the
chain is authoritative (local image-source mode) a bare reference outside the
provider catalog fails the build naming it; in registry mode it is a warning.
A reference with a default, and an excluded one, never fails.

The file is regenerated on every ``osprey build`` and every start, and its
digest is interpolated into the worker's ``osprey.dispatch-worker.env.digest``
label, so a rotated chain value recreates the worker.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from osprey.deployment.errors import DeploymentPreconditionError
from osprey_connectors.logger import get_logger
from osprey_connectors.safety_file import atomic_replace

logger = get_logger("deployment.dispatch_worker_env")

#: The file every dispatch-worker container's ``env_file:`` names.
DISPATCH_WORKER_ENV_FILENAME = ".env.dispatch-worker"
#: The variable the worker's digest label is interpolated from.
DIGEST_ENV = "OSPREY_DISPATCH_WORKER_ENV_DIGEST"

#: The forge services' variables: only the forge holders are handed them.
_FORGE_PREFIXES = ("CHANGE_PROPOSALS_", "PANEL_BUILDER_")
#: Proxy settings arrive by the per-invocation proxy override, never this file.
_PROXY_VARS = frozenset(
    name
    for base in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY")
    for name in (base, base.lower())
)
#: The worker's own variables, by prefix and by name.
_OWN_PREFIXES = ("DISPATCH_",)
_OWN_NAMES = frozenset({"RETENTION_DAYS"})
#: A launch token is granted by its predicate only, never by a reference.
_LAUNCH_TOKEN_SUFFIX = "_LAUNCH_TOKEN"  # noqa: S105 -- a variable-name suffix, holds no secret

#: Credentials an entitlement predicate grants (``_granted_names``). A
#: ``${NAME}`` reference never brings one in: the predicate is the boundary,
#: and a read-only render's servers may name a credential it is denied.
_PREDICATE_GOVERNED = frozenset({"EVENT_DISPATCHER_TOKEN", "ARIEL_DB_PASSWORD", "GRAPHDB_PASSWORD"})

#: Every braced reference inside a string, not only a whole-value one: group 1
#: is the name, group 2 the operator and default when there is one.
_REFERENCE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)((?::?[-=?+])[^}]*)?\}")

#: The Claude Code settings files a render carries, whose ``env`` blocks the
#: agent's processes inherit.
_SETTINGS_FILES = (".claude/settings.json", ".claude/settings.local.json")

_BANNER = (
    "# OSPREY dispatch-worker runtime env (.env.dispatch-worker) — gitignored, mode 0600.\n"
    "# Handed to every dispatch-worker container by its compose `env_file:` in place\n"
    "# of the deployment's env chain: an allow-list derived from .env.shared + .env\n"
    "# by `osprey build` and every `osprey up`. Edit the chain, never this file.\n"
)
_FILE_MODE = 0o600


class DispatchWorkerEnvError(DeploymentPreconditionError):
    """The dispatch worker's env file cannot be generated or is missing."""

    summary = "The dispatch worker's env file cannot be written"


@dataclass
class DispatchWorkerEnvReport:
    """What one pass did: the file it names and whether it wrote it."""

    path: Path | None = None
    written: bool = False


def worker_deployed(config: Mapping[str, Any] | None) -> bool:
    """True when this deployment runs dispatch workers."""
    deployed = (config or {}).get("deployed_services") or []
    return "dispatch_worker" in [str(name) for name in deployed]


def _web_terminals(config: Mapping[str, Any]) -> dict[str, Any]:
    modules = config.get("modules")
    block = modules.get("web_terminals") if isinstance(modules, Mapping) else None
    return dict(block) if isinstance(block, Mapping) else {}


def chain_is_authoritative(config: Mapping[str, Any]) -> bool:
    """Local image-source mode, where the chain on this host is the deployment's env.

    Registry mode — the default, a deployment with no ``web_terminals`` block
    included — is answered elsewhere (CI), so an absent variable there only warns.
    """
    from osprey.deployment.web_terminals.roster import effective_image_source

    return effective_image_source(_web_terminals(config)) == "local"


def worker_render_dir(config: Mapping[str, Any], build_dir: Path) -> Path:
    """The render the worker's agent runs: its tier's container render, or the deployment's."""
    from osprey.deployment.web_terminals.render_images import resolve_dispatch_tier
    from osprey.utils.workspace import IMAGE_DIR_NAME
    from osprey_connectors.workspace import BUILD_DIR_NAME

    tier = None
    with contextlib.suppress(ValueError):
        tier = resolve_dispatch_tier(config, strict=False)
    if tier and tier.get("project"):
        candidate = build_dir / IMAGE_DIR_NAME / str(tier["project"]) / BUILD_DIR_NAME
        if candidate.is_dir():
            return candidate
    return build_dir


def _load_mapping(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        if path.suffix == ".json":
            return json.loads(text)
        import yaml

        return yaml.safe_load(text)
    except Exception:
        return None


def worker_render_config(config: Mapping[str, Any], build_dir: Path) -> dict[str, Any]:
    """The ``config.yml`` the worker reads: the staged copy when there is one."""
    staged = build_dir / "services" / "dispatch_worker" / "config.yml"
    for path in (staged, worker_render_dir(config, build_dir) / "config.yml"):
        loaded = _load_mapping(path)
        if isinstance(loaded, dict):
            return loaded
    return {}


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def string_references(*values: Any) -> dict[str, bool]:
    """``{name: may_fail}`` for every ``${NAME}`` inside any string of ``values``.

    ``may_fail`` is False when any occurrence carries a ``-``/``:-`` default.
    """
    found: dict[str, bool] = {}
    for text in _strings(values):
        for match in _REFERENCE_RE.finditer(text):
            name, operator = match.group(1), match.group(2) or ""
            defaulted = operator.lstrip(":").startswith("-")
            found[name] = found.get(name, True) and not defaulted
    return found


def _excluded(name: str) -> bool:
    return name.startswith(_FORGE_PREFIXES) or name in _PROXY_VARS


def worker_references(render_config: Mapping[str, Any], render_dir: Path) -> dict[str, bool]:
    """Every variable the worker's render references, ``{name: may_fail}``.

    The provider catalog (``api.providers``) is not swept: it lists every
    provider the framework knows, and the one in use is the provider subset's
    to grant.
    """
    rest = {key: value for key, value in render_config.items() if key != "api"}
    api_rest = {
        key: value for key, value in (render_config.get("api") or {}).items() if key != "providers"
    }
    settings_env: list[Any] = []
    for settings in _SETTINGS_FILES:
        loaded = _load_mapping(render_dir / settings)
        if isinstance(loaded, Mapping):
            settings_env.append(loaded.get("env"))
    return string_references(rest, api_rest, _load_mapping(render_dir / ".mcp.json"), *settings_env)


def _granted_names(render_config: Mapping[str, Any]) -> list[str]:
    """The per-render grants a web terminal on this render gets, by variable name."""
    from osprey.bluesky_bridge_connection import LANE_KEYS, lane_env_prefix
    from osprey.deployment.web_terminals.roster import (
        config_archiver_credential_envs,
        config_channel_directory_credential_envs,
        config_needs_ariel_password,
        config_needs_dispatcher_token,
        config_needs_graphdb_password,
        config_needs_launch_token_for,
    )

    names: list[str] = []
    if config_needs_dispatcher_token(render_config):
        names.append("EVENT_DISPATCHER_TOKEN")
    if config_needs_ariel_password(render_config):
        names.append("ARIEL_DB_PASSWORD")
    if config_needs_graphdb_password(render_config):
        names.append("GRAPHDB_PASSWORD")
    names.extend(config_archiver_credential_envs(render_config))
    names.extend(config_channel_directory_credential_envs(render_config))
    names.extend(
        f"{lane_env_prefix(lane)}{_LAUNCH_TOKEN_SUFFIX}"
        for lane in LANE_KEYS
        if config_needs_launch_token_for(render_config, lane)
    )
    return names


def worker_env(
    config: Mapping[str, Any], build_dir: Path, chain: Mapping[str, str]
) -> tuple[dict[str, str], list[str]]:
    """The file's entries and the failing references the chain does not set.

    Args:
        config: The deploy config.
        build_dir: The render to read the worker's config from.
        chain: The merged env chain.

    Returns:
        ``(entries, missing)``: ``missing`` holds every bare reference that is
        neither excluded, predicate-governed, nor set.
    """
    from osprey.deployment.web_terminals.env_production import render_runtime_subset

    render_config = worker_render_config(config, build_dir)
    entries: dict[str, str] = dict(render_runtime_subset(render_config, dict(chain)))
    for name in _granted_names(render_config):
        if name in chain:
            entries[name] = chain[name]
    missing: list[str] = []
    references = worker_references(render_config, worker_render_dir(config, build_dir))
    for name, may_fail in sorted(references.items()):
        if _excluded(name) or name.endswith(_LAUNCH_TOKEN_SUFFIX) or name in _PREDICATE_GOVERNED:
            continue
        if name in chain:
            entries.setdefault(name, chain[name])
        elif may_fail:
            missing.append(name)
    for name, value in chain.items():
        if name.startswith(_OWN_PREFIXES) or name in _OWN_NAMES:
            entries.setdefault(name, value)
    return {name: value for name, value in entries.items() if not _excluded(name)}, missing


def render_worker_env(entries: Mapping[str, str]) -> str:
    """The full text of the file: banner, then one line per entry."""
    from osprey.deployment.dotenv import format_env_line

    return _BANNER + "".join(f"{format_env_line(k, v)}\n" for k, v in entries.items())


def _write(path: Path, content: str) -> bool:
    """Replace ``path`` whole at mode 0600 unless it already holds ``content``."""
    with contextlib.suppress(OSError):
        if path.read_text(encoding="utf-8") == content and (path.stat().st_mode & 0o777) == (
            _FILE_MODE
        ):
            return False
    atomic_replace(path, content.encode("utf-8"), mode=_FILE_MODE)
    return True


def ensure_dispatch_worker_env(
    config: Mapping[str, Any] | None,
    root: Path | str,
    *,
    build_dir: Path | str | None = None,
    require_file: bool = False,
) -> DispatchWorkerEnvReport:
    """Write ``.env.dispatch-worker`` from the env chain, when the worker is deployed.

    Does nothing when no dispatch worker is deployed. With no env chain it
    writes nothing: a CI artifact build has none, and its deploy host builds
    again with the host's chain. ``require_file`` is the start path's demand:
    no chain and no file there means the host never ran ``osprey build``.

    Args:
        config: The deploy config (``deployed_services``, ``services``,
            ``modules.web_terminals``).
        root: The deployment repo root, where the chain and the file live.
        build_dir: The render to read the worker's config from; the repo's
            ``build/`` when omitted (a build passes its staged tree).
        require_file: Raise when there is no chain and no file.

    Returns:
        The file's path and whether this pass wrote it.

    Raises:
        DispatchWorkerEnvError: A failing reference is unset in local
            image-source mode, or ``require_file`` finds neither chain nor file.
    """
    from osprey_connectors.dotenv import chain_files, merge_chain
    from osprey_connectors.workspace import BUILD_DIR_NAME

    report = DispatchWorkerEnvReport()
    if not worker_deployed(config):
        return report
    config = dict(config or {})
    repo_root = Path(root)
    path = repo_root / DISPATCH_WORKER_ENV_FILENAME
    report.path = path
    if not chain_files(repo_root):
        if require_file and not path.is_file():
            raise DispatchWorkerEnvError(
                f"{DISPATCH_WORKER_ENV_FILENAME} is missing at {repo_root} and there is no "
                "env chain (.env.shared, .env) to generate it from",
                "Put this host's .env in place and run `osprey build` on this host, "
                "then start again.",
            )
        return report
    chain = merge_chain(repo_root)
    render = Path(build_dir) if build_dir is not None else repo_root / BUILD_DIR_NAME
    entries, missing = worker_env(config, render, chain)
    if missing:
        named = ", ".join(missing)
        if chain_is_authoritative(config):
            raise DispatchWorkerEnvError(
                f"the dispatch worker's render references {named}, which the env chain "
                "does not set",
                f"Set {named} in .env (or .env.shared), or give the reference a "
                "`${NAME:-default}`, then run `osprey build` again.",
            )
        logger.warning(
            "The dispatch worker's render references %s, which the env chain does not "
            "set; %s is written without it.",
            named,
            DISPATCH_WORKER_ENV_FILENAME,
        )
    report.written = _write(path, render_worker_env(entries))
    return report


def digest_env(repo_root: Path | str, config: Mapping[str, Any] | None) -> dict[str, str]:
    """``{DIGEST_ENV: sha256}`` for a deployment with dispatch workers, else empty.

    Never raises: a file that cannot be read contributes an empty digest.
    """
    from osprey.agent_record.credentials import files_digest

    if not worker_deployed(config):
        return {}
    return {DIGEST_ENV: files_digest(repo_root, [DISPATCH_WORKER_ENV_FILENAME])}
