"""Build-profile config dataclasses — the schema a profile YAML deserializes into.

The declarative half of the build profile: the nested config blocks a
``profile.yml`` may declare (``mcp_servers``, ``lifecycle``, ``env``,
``services``, ``dispatch``, ``bluesky``, ``virtual_accelerator``,
``bluesky_web``, ``nextcloud_bridge``, ``gchat_bridge``, ``teams_bridge``,
``slack_bridge``, ``watchdogs``) plus the
checkers that hold their environment-variable names to
:data:`~osprey_connectors.connection.ENV_NAME_RE`. Parsing, inheritance
merging, and validation live in
:mod:`osprey.cli.build_profile_load`, :mod:`osprey.cli.build_profile_merge`,
and :mod:`osprey.cli.build_profile_model`, respectively; this module is a
leaf holding only the shapes, so the service injectors can type against them
without importing the loader.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from osprey.deployment.host_binding import HostBinding, host_binding_of, osprey_owns_binding
from osprey.dispatch_pool_defaults import DEFAULT_MAX_CONCURRENT_RUNS, DEFAULT_MAX_QUEUE_DEPTH
from osprey.port_layout import (
    DEFAULT_PORT_BASE,
    SLOTS_BY_NAME,
    layout_port_field,
    layout_ports,
)
from osprey.repo_layout import entry as root_entry
from osprey.utils.workspace import LAYER_DIRNAMES, TIERS_DIRNAME, layer_dir_kind
from osprey_connectors.connection import ENV_NAME_RE

WatchdogsBlock = dict[str, dict[str, Any]]
"""The ``watchdogs:`` block as an author spells it: watchdog name to its keys.

The rules, and the parsed definitions, are :mod:`osprey.services.watchdog.config`'s:
one parser serves profile validation and the runtime, and a render writes the
block back out, so the profile keeps the map itself rather than a parsed copy."""

MOUNT_KEYS: tuple[str, ...] = ("source", "target")
"""The keys of one ``mounts:`` entry. There is no mode key: every mount is read-only."""

RESERVED_MOUNT_TARGETS: tuple[str, ...] = ("/app", "/osprey")
"""Container directories a ``mounts:`` target may not be, be inside or hold:
the project image's own files, and where the application runtime binds the
container's config, state, spool and control tree."""

NetworkMode = Literal["bridge", "host"]
"""How a deployed service attaches to the network."""

VALID_NETWORK_MODES: tuple[NetworkMode, ...] = ("bridge", "host")
"""The closed network vocabulary, in declaration order. ``bridge`` is the
compose-managed project network every service has always used; ``host`` shares
the host's network namespace, which is what a site needs when a service must
see broadcast traffic (control-system protocols, discovery) or reach ports
published on the host. Consumers branch on exactly these two, so a third mode
is a deliberate addition here rather than a string a profile can invent."""

DEFAULT_NETWORK_MODE: NetworkMode = "bridge"

#: How the event dispatcher and its workers reach each other. ``http``: the
#: dispatcher dials each worker's own port. ``bus``: every worker connects to
#: the dispatcher's one ZeroMQ bus and listens on no port (``osprey.dispatch.bus``).
DispatchTransport = Literal["http", "bus"]

#: The members of :data:`DispatchTransport`, for validation.
VALID_DISPATCH_TRANSPORTS: tuple[str, ...] = ("http", "bus")
"""Attachment a service gets when it declares none — the behaviour that
existed before the axis, so an unset ``network:`` renders as it always did."""


def network_mode_errors(value: Any, key: str) -> list[str]:
    """Return the problems with one ``network:`` declaration (empty when valid).

    Accumulates rather than raising, the way :meth:`BuildProfile.validate`
    does, so a profile author sees every axis problem at once.

    Args:
        value: The declared mode, exactly as it came out of the YAML.
        key: Dotted path of the declaration (e.g. ``"dispatch.network"``),
            used verbatim in the message so the author can find it.

    Returns:
        Human-readable error messages; empty when ``value`` names a mode in
        :data:`VALID_NETWORK_MODES`.
    """
    if isinstance(value, str) and value in VALID_NETWORK_MODES:
        return []
    message = f"{key} must be one of {', '.join(VALID_NETWORK_MODES)} (got {value!r})"
    if isinstance(value, bool):
        # A bare `network: on` is read on the YAML 1.1 resolver as the bool
        # True, so the author sees their own spelling reported back as a
        # boolean they never wrote. Name the resolver rather than let them
        # re-read the same line looking for a typo that is not there.
        message += ". A bare yes/no/on/off in YAML parses as a boolean — quote the value."
    return [message]


def mounts_errors(value: Any, key: str) -> list[str]:
    """Return the problems with one ``mounts:`` list (empty when valid).

    The ``mounts:`` axis binds host paths read-only into an application's
    ``runtime: osprey`` container: a lattice repository on a network share, a
    physics code's binaries the project image does not carry. Each entry is a
    mapping of exactly ``source``, an absolute host path spelled literally, and
    ``target``, an absolute container path outside
    :data:`RESERVED_MOUNT_TARGETS`. Accumulates rather than raises, like
    :func:`network_mode_errors`. Whether a source exposes a path the deployment
    protects is the render's check, which knows those paths.

    Args:
        value: The declared list, exactly as it came out of the YAML.
        key: Dotted path of the declaration, used verbatim in the messages.

    Returns:
        Human-readable error messages; empty when every entry is well-formed.
    """
    if not isinstance(value, list):
        return [f"{key} must be a list of {{source, target}} mappings (got {type(value).__name__})"]
    errors: list[str] = []
    targets: dict[str, int] = {}
    for index, entry in enumerate(value):
        where = f"{key}[{index}]"
        if not isinstance(entry, dict):
            errors.append(
                f"{where} must be a mapping of source and target (got {type(entry).__name__})"
            )
            continue
        errors.extend(
            f"{where}.{extra} is not a key of a mount ({', '.join(MOUNT_KEYS)}): every "
            "mount is read-only"
            for extra in sorted(str(name) for name in entry if name not in MOUNT_KEYS)
        )
        if missing := [name for name in MOUNT_KEYS if name not in entry]:
            errors.append(f"{where} lacks {' and '.join(missing)}")
            continue
        source, target = entry["source"], entry["target"]
        if isinstance(source, str) and "$" in source:
            errors.append(
                f"{where}.source may not carry a variable (got {source!r}): its value is "
                "unknown when the deployment is rendered"
            )
        elif not isinstance(source, str) or not source.startswith("/"):
            errors.append(f"{where}.source must be an absolute host path (got {source!r})")
        if not isinstance(target, str) or not target.startswith("/"):
            errors.append(f"{where}.target must be an absolute container path (got {target!r})")
            continue
        if "$" in target:
            errors.append(f"{where}.target may not carry a variable (got {target!r})")
            continue
        parts = PurePosixPath(target).parts
        if ".." in parts:
            errors.append(f"{where}.target may not carry `..` (got {target!r})")
            continue
        normal = PurePosixPath(target).as_posix()
        if normal == "/":
            errors.append(f"{where}.target is the container's root")
            continue
        reserved = next(
            (
                root
                for root in RESERVED_MOUNT_TARGETS
                if normal == root or normal.startswith(f"{root}/")
            ),
            None,
        )
        if reserved is not None:
            errors.append(
                f"{where}.target is inside {reserved}, which the container's own files and "
                f"binds use (got {target!r})"
            )
            continue
        if normal in targets:
            errors.append(
                f"{where}.target {normal} is already the target of {key}[{targets[normal]}]"
            )
            continue
        targets[normal] = index
    return errors


def env_names_errors(value: Any, key: str) -> list[str]:
    """Return the problems with one ``env:`` name list (empty when valid).

    The ``env:`` axis names HOST variables a service passes through to its
    container; it carries names, never values, so a declaration is well-formed
    exactly when it is a list of environment-variable names. Like
    :func:`network_mode_errors` it accumulates rather than raises, and reports
    every bad entry rather than the first, so an author fixes the whole list in
    one pass.

    Both cases are admitted: the proxy family (``http_proxy`` / ``https_proxy`` /
    ``no_proxy``) is conventionally lowercase, and ``urllib``'s ``getproxies()``
    (hence httpx and requests) reads whichever spelling comes last in the
    environment, so an uppercase-only passthrough is overruled by a lowercase twin
    the container runtime injects after the compose ``environment:`` block.

    Args:
        value: The declared list, exactly as it came out of the YAML.
        key: Dotted path of the declaration (e.g. ``"services.gchat_bridge.env"``),
            used verbatim in the messages so the author can find it.

    Returns:
        Human-readable error messages; empty when ``value`` is a list of names
        matching :data:`~osprey_connectors.connection.ENV_NAME_RE`.
    """
    if not isinstance(value, list):
        message = f"{key} must be a list of environment variable names (got {type(value).__name__})"
        if isinstance(value, bool):
            message += ". A bare yes/no/on/off in YAML parses as a boolean — quote the value."
        elif isinstance(value, str):
            message += f". A single name is still a list — write it as [{value}]."
        return [message]

    errors: list[str] = []
    for index, name in enumerate(value):
        if isinstance(name, str) and ENV_NAME_RE.match(name):
            continue
        message = (
            f"{key}[{index}] must be an environment variable name matching "
            f"[A-Za-z_][A-Za-z0-9_]* (got {name!r})"
        )
        if isinstance(name, bool):
            # A bare `- on` entry is read on the YAML 1.1 resolver as a bool,
            # so the author sees a value they never wrote. Name the resolver
            # rather than let them hunt for a typo that is not there.
            message += ". A bare yes/no/on/off in YAML parses as a boolean — quote the name."
        errors.append(message)
    return errors


@dataclass
class ProfileProvenance:
    """What a materialized profile was emitted from (``provenance:``).

    Written by ``osprey init`` and never by hand. It is the MACHINE-READABLE record of the profile's source — the emitted header
    says the same thing in prose, for people. What the preset produced is
    saved beside it, under ``.osprey/preset-base/``
    (:mod:`~osprey.cli.build_profile_updates`), and that saved copy, not this
    hash, is what tells a preset's later changes from the operator's edits. A
    profile is the source of truth once it exists, so a difference from the
    preset is never refused: ``osprey validate`` and ``osprey build`` only say
    when the preset has changed since, and ``osprey init --revalidate`` applies
    what it changed.
    """

    preset: str
    """Bundled preset name the profile was materialized from."""
    preset_hash: str
    """Content hash of that preset as resolved at materialization time."""
    providers_hash: str = ""
    """Content hash of the packaged provider catalog the repo's
    ``providers.yml`` last took: the one ``osprey init`` wrote it from, or
    ``osprey init --revalidate`` last brought it up to
    (:func:`~osprey.profiles.providers.compute_providers_hash`). Empty for a
    profile emitted before the catalog became a sibling file — the catalog note
    is then simply not drawn, which is right: there is nothing to compare."""


@dataclass
class McpServerDef:
    """Definition of an MCP server to inject into a built project."""

    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    permissions: dict[str, list[str]] = field(default_factory=dict)
    # permissions: {"allow": ["tool1"], "ask": ["tool2"]}  # noqa: ERA001 -- an example value
    url: str | None = None  # Remote transport URL (mutually exclusive with command)
    # Wire transport for URL servers: "http" (streamable-HTTP, the default) or
    # "sse" (legacy Server-Sent Events). Stdio servers (command) must not set
    # it — load_profile rejects that.
    transport: str = "http"
    # Single port the HTTP MCP service binds AND publishes. Compose maps
    # host:port → container:port 1:1, so consumers can derive every URL
    # variant from this single value. Mutually exclusive with command;
    # compatible with url (a port hint for non-Claude consumers).
    port: int | None = None
    # Hook presets the registry attaches to this server's tools:
    # {"pre_tool_use": ["approval", ...]}. Persisted verbatim into
    # claude_code.servers.<name>.hooks.
    hooks: dict[str, list[str]] = field(default_factory=dict)
    # The server's write tools as bare names (no mcp__ prefix, no pattern).
    # None means the server declares no list; [] declares that none writes.
    # Validated as written — the build never queries the server's tool list.
    writes: list[str] | None = None
    # The render-context key that must be truthy for the server to render;
    # a projected ``shown_when: panel`` server's is ``panel:<panel id>``.
    condition: str | None = None
    # The application this server is projected for; None for any other server.
    app: str | None = None
    # An application server's confirm tools as bare names: each acts outside
    # the control system and is put to a person on every call. Projected from
    # the application's ``tools.confirm``; None for any other server.
    confirms: list[str] | None = None


ListsMode = Literal["own", "add"]
"""How a login's selection lists relate to the deployment's: ``add`` lays them
over the deployment's own, ``own`` takes them from the login file alone."""

LISTS_MODES: tuple[ListsMode, ...] = ("own", "add")
"""The closed ``lists:`` vocabulary."""

DEFAULT_LISTS_MODE: ListsMode = "add"
"""What a login that spells no ``lists:`` means."""


@dataclass
class AppServiceAxes:
    """The deployment's axes for one container of an application
    (``apps.<name>.services.<key>``, the key being the manifest's container key).

    Only the axes a deployment sets per host; everything else about the
    container is the application's own, in its ``app.yml`` or compose fragment.
    """

    network: Any = None
    """The container's attachment (:data:`VALID_NETWORK_MODES`); ``None`` keeps
    :data:`DEFAULT_NETWORK_MODE`. Held as written and checked by the validator,
    so every bad spelling is reported at once."""
    env: Any = None
    """Host variable names passed through to the container; ``None`` adds none."""
    mounts: Any = None
    """Host directories or files a ``runtime: osprey`` container is bound
    read-only (``[{source, target}]``, checked by :func:`mounts_errors`);
    ``None`` binds none."""


@dataclass
class AppEntry:
    """One application in the deployment's ``apps:`` block.

    Listing an application turns it on; there is no ``enabled`` key. Its tool
    server is projected by the build from its manifest, so no tool-server key
    is written here. The entry is the application's one line: who sees it
    (``shown``), whose panel stays off the sidebar (``panel_hidden``) and who
    opens it (``access``), each keyed by members — ``host``, ``tier:<t>``,
    ``user:<id>``, ``roster`` or a card name. Only ``profile.yml`` spells it; a
    login file carries no ``apps:``.
    """

    config: dict[str, Any] = field(default_factory=dict)
    """Free-form settings, handed to the application as a rendered file."""
    services: dict[str, AppServiceAxes] = field(default_factory=dict)
    """Per-container axes, keyed by the manifest's container keys."""
    shown: tuple[str, ...] | None = None
    """The members the application is shown to, as written; ``()`` is nobody.
    ``None`` (no line) keeps the default: shown on the host render and on each
    tier as its ``lists:`` mode gives (shown under ``add``, hidden under ``own``)."""
    access: Mapping[str, list[str] | str] | None = None
    """Who opens the application's panel, per member: each value is an access
    set in the words a shared roster card's ``access`` uses. ``None`` is every
    user of each render that shows it. The tier alone decides writes."""
    panel_hidden: Mapping[str, bool] = field(default_factory=dict)
    """Per member, whether a card that shows the application keeps its panel
    off the sidebar until someone adds it (the ``web.panels.<id>.hidden`` of a
    panel the build projects); a member not named gives the panel its row."""


@dataclass
class LifecycleStep:
    """A single command to run during a lifecycle phase."""

    name: str
    run: str
    cwd: str | None = None
    timeout: int = 120  # seconds; override per-step in YAML
    stream: bool = False  # stream stdout in real-time for this step


@dataclass
class LifecycleConfig:
    """Lifecycle commands run before/after build and for validation."""

    pre_build: list[LifecycleStep] = field(default_factory=list)
    post_build: list[LifecycleStep] = field(default_factory=list)
    validate: list[LifecycleStep] = field(default_factory=list)


@dataclass
class EnvConfig:
    """Environment variable template configuration."""

    required: list[str] = field(default_factory=list)
    # Names the deployment's own env chain owns outright. `required` says a
    # variable must be set somewhere; `pinned` says where — the chain under the
    # repo root, and nowhere else. Deploy-side probes read this back off the
    # repo's profile.yml to judge whether a value reaching the stack came from
    # the store or from around it. Same upper-snake names as `required`.
    pinned: list[str] = field(default_factory=list)
    defaults: dict[str, str] = field(default_factory=dict)


@dataclass
class EnvironmentConfig:
    """The Python environment agent-authored code executes in (``environment:`` block).

    Distinct from :class:`EnvConfig` (the ``env:`` block), which templates
    environment *variables*. This block describes the *interpreter and packages*
    the project's environment is built from.

    There is deliberately no mode flag. :attr:`python` may name either a bare
    interpreter or the interpreter of an already-initialised venv — a venv's
    python *is* an interpreter, so both bases take the identical path when the
    project environment is created. What distinguishes a venv base is that its
    installed distributions can additionally be frozen into the project's
    dependency record, with :attr:`inherit_exclude` naming distributions to
    leave out of that freeze.

    Basing an environment on a venv's interpreter does **not** inherit that
    venv's packages (``uv venv --python <venv>/bin/python`` yields an empty
    environment); the freeze is what reproduces them.
    """

    python: str | None = None
    """Absolute path (``~`` is expanded) to the interpreter the project
    environment is based on. ``None`` — the default — means the build uses its
    own interpreter, i.e. no custom base."""

    packages: list[str] = field(default_factory=list)
    """Additional requirement specifiers (PEP 508) to install into the project
    environment. Independent of, and additive to, ``BuildProfile.dependencies``."""

    inherit_exclude: list[str] = field(default_factory=list)
    """Distribution names to omit when freezing a venv base's installed
    packages. Only meaningful when :attr:`python` is a venv interpreter —
    validation rejects it otherwise, since a bare interpreter has no installed
    set to exclude from."""

    def resolved_python(self) -> Path | None:
        """Return :attr:`python` as a ``~``-expanded path, or ``None`` when unset.

        Returns:
            The interpreter path, or ``None`` if no custom base is declared.
            Validation guarantees the path is absolute, existing, and
            executable whenever it is not ``None``.
        """
        if not self.python:
            return None
        return Path(self.python).expanduser()

    def venv_base(self) -> Path | None:
        """Return the venv root when :attr:`python` is a venv's interpreter.

        Venv-ness is *detected*, not declared: a ``pyvenv.cfg`` beside the
        interpreter's directory (``<venv>/bin/python`` → ``<venv>/pyvenv.cfg``)
        marks the base as a venv.

        Returns:
            The venv root directory, or ``None`` when :attr:`python` is unset or
            names a bare interpreter. ``venv_base() is not None`` is therefore
            the venv-base predicate.
        """
        python = self.resolved_python()
        if python is None:
            return None
        # `<venv>/bin/python` first (the posix layout); fall back to an
        # interpreter sitting directly in the venv root.
        for candidate in (python.parent.parent, python.parent):
            if (candidate / "pyvenv.cfg").is_file():
                return candidate
        return None


@dataclass
class ServiceDef:
    """Definition of a container service for ``osprey up``.

    :attr:`config` is a free-form pass-through: whatever a profile declares
    under ``services.<name>.config`` is written to the rendered ``config.yml``
    and is visible to the service's compose template. Five keys in it are
    understood by the build itself, each validated by
    :meth:`BuildProfile.validate` and read through an accessor:

    - ``network:`` — the service's attachment, one of
      :data:`VALID_NETWORK_MODES` and defaulting to
      :data:`DEFAULT_NETWORK_MODE`; read through :meth:`network_mode`.
    - ``env:`` — host environment variable NAMES the service passes through to
      its container, defaulting to none; read through :meth:`env_names`.
    - ``http:`` — whether the service answers HTTP on the port it publishes, so
      the deploy summary shows its address as a link; defaults to
      :data:`DEFAULT_SPEAKS_HTTP`, read through :meth:`speaks_http`.
    - ``listens:`` — false when the service opens no listening socket;
      defaults to true.
    - ``bind_env:`` — the environment variable its compose template renders
      the bind address into; defaults to none. With ``listens:``, read through
      :meth:`host_binding`, and consulted only under ``network: host``.
    """

    template: str  # Path to template dir (relative to profile dir)
    config: dict[str, Any] = field(default_factory=dict)

    def network_mode(self) -> str:
        """Return the service's declared network attachment.

        The single place the axis default is applied for a declared service,
        so a consumer never has to spell ``"bridge"`` itself.

        Returns:
            The declared mode, or :data:`DEFAULT_NETWORK_MODE` when the service
            declares none. Guaranteed to name a mode in
            :data:`VALID_NETWORK_MODES` for any profile that passed
            :meth:`BuildProfile.validate`.
        """
        if not isinstance(self.config, dict):
            return DEFAULT_NETWORK_MODE
        mode = self.config.get("network", DEFAULT_NETWORK_MODE)
        # A non-string here means the profile never passed validation (a bare
        # `network: on` reaches this as a bool); fall back rather than hand a
        # consumer a value it would compare against the vocabulary and miss.
        return mode if isinstance(mode, str) else DEFAULT_NETWORK_MODE

    def env_names(self) -> list[str]:
        """Return the host variable names the service passes through, in order.

        The single place the axis default is applied for a declared service, so
        a renderer never has to spell the empty case itself. Order is the
        author's, because it is what the rendered ``environment:`` block shows.

        Returns:
            The declared names, or an empty list when the service declares
            none. Every entry is guaranteed to match
            :data:`~osprey_connectors.connection.ENV_NAME_RE` for any profile
            that passed :meth:`BuildProfile.validate`.
        """
        if not isinstance(self.config, dict):
            return []
        names = self.config.get("env", [])
        # A non-list here means the profile never passed validation; hand a
        # consumer nothing rather than something it would iterate as characters.
        if not isinstance(names, list):
            return []
        return [name for name in names if isinstance(name, str)]

    def speaks_http(self) -> bool:
        """Whether the service answers HTTP on the port it publishes.

        The framework's own services are recognised by name; a facility's are
        not, and nothing about a service definition says what protocol sits
        behind its port. This is the service telling the deploy summary, so its
        address is printed as a link an operator can open rather than as a bare
        ``host:port``.

        Returns:
            The declared value, or :data:`DEFAULT_SPEAKS_HTTP` when the service
            declares none. A non-boolean means the profile never passed
            :meth:`BuildProfile.validate`; it reads as the default rather than
            being coerced, since the wrong direction hands out a dead link.
        """
        if not isinstance(self.config, dict):
            return DEFAULT_SPEAKS_HTTP
        declared = self.config.get("http", DEFAULT_SPEAKS_HTTP)
        return declared if isinstance(declared, bool) else DEFAULT_SPEAKS_HTTP

    def host_binding(self) -> HostBinding:
        """Return what the service declares it binds on the host network.

        Returns:
            The declaration read by :func:`host_binding_of`, which applies the
            defaults and reads a malformed value as undeclared.
        """
        return host_binding_of(self.config)


DEFAULT_SPEAKS_HTTP = False
"""Whether a declared service is fronted by HTTP when it says nothing.

False, because that is the safe direction: a binary-protocol service shown as a
bare address is merely terse, while one shown as ``http://…`` hands an operator
a link that cannot open."""


def http_errors(value: Any, key: str) -> list[str]:
    """Return the problems with one ``http:`` declaration (empty when valid).

    The twin of :func:`network_mode_errors`, and accumulating for the same
    reason: :meth:`BuildProfile.validate` reports every axis problem at once.

    Args:
        value: The declared value, exactly as it came out of the YAML.
        key: Dotted path of the declaration (e.g.
            ``"services.facility-mcp.http"``), used verbatim in the message.

    Returns:
        Human-readable error messages; empty when *value* is a boolean.
    """
    if isinstance(value, bool):
        return []
    return [
        f"{key} must be true or false — whether this service answers HTTP on the "
        f"port it publishes (got {value!r})"
    ]


def listens_errors(value: Any, key: str) -> list[str]:
    """Return the problems with one ``listens:`` declaration (empty when valid).

    Args:
        value: The declared value, exactly as it came out of the YAML.
        key: Dotted path of the declaration, used verbatim in the message.

    Returns:
        Human-readable error messages; empty when *value* is a boolean.
    """
    if isinstance(value, bool):
        return []
    return [
        f"{key} must be true or false — false says this service opens no listening "
        f"socket (got {value!r})"
    ]


def bind_env_errors(value: Any, key: str) -> list[str]:
    """Return the problems with one ``bind_env:`` declaration (empty when valid).

    Args:
        value: The declared value, exactly as it came out of the YAML.
        key: Dotted path of the declaration, used verbatim in the message.

    Returns:
        Human-readable error messages; empty when *value* is a variable name
        matching :data:`~osprey_connectors.connection.ENV_NAME_RE`.
    """
    if isinstance(value, str) and ENV_NAME_RE.match(value):
        return []
    return [
        f"{key} must name the environment variable its compose template renders the "
        f"bind address into (got {value!r})"
    ]


def osprey_declares_binding(
    name: str, services: Mapping[str, ServiceDef], profile_dir: Path
) -> bool:
    """Whether OSPREY, not the profile, declares what service ``name`` binds.

    The profile-side reading of
    :func:`~osprey.deployment.host_binding.osprey_owns_binding`: the template
    comes from the profile's ``services:`` entry (none for an injected
    service), and a service is claimed when a ``services/<name>`` directory
    sits beside the profile.

    Args:
        name: The ``services.<name>`` key.
        services: The profile's ``services:`` entries.
        profile_dir: Directory holding the profile, where a claimed service
            lives.

    Returns:
        True when the build writes OSPREY's own declaration for ``name``.
    """
    entry = services.get(name)
    return osprey_owns_binding(
        name,
        template=entry.template if entry is not None else None,
        claimed=(profile_dir / root_entry("services").path / name).is_dir(),
    )


@dataclass
class DispatchConfig:
    """Event-dispatch configuration for a build profile (opt-in via the ``dispatch:`` key).

    Consumed by the build pipeline's dispatch-injection step to deploy the
    event_dispatcher + dispatch_worker services. All ports/counts are validated
    by :meth:`BuildProfile.validate`.
    """

    # Bundled trigger-file name (e.g. "tutorial_triggers.yml") or profile-relative path.
    triggers: str
    worker_count: int = 1
    workspace_mode: Literal["isolated", "shared"] = "isolated"
    max_concurrent_runs: int = DEFAULT_MAX_CONCURRENT_RUNS
    max_queue_depth: int = DEFAULT_MAX_QUEUE_DEPTH
    dispatcher_port: int = layout_port_field("dispatcher")
    """Host port the event dispatcher publishes, at the layout's ``dispatcher``
    slot.

    The default here is that slot at the layout's OWN base, which is right only
    where there is no config to resolve — a hand-built ``DispatchConfig`` that
    never went through the profile loader. A profile that leaves the key
    unspelled does NOT get this number: ``_parse_profile`` fills it from the
    base the profile resolved, so the rendered config and the compose
    templates' ``osprey_ports`` defaults name the same port."""

    worker_port_base: int = layout_port_field("worker", 1)
    """Host port dispatch worker 1 publishes, at the first index of the layout's
    ``worker`` band. Worker *i* is at ``worker_port_base + (i - 1) *
    worker_port_stride``, and only in host-network mode: bridge-mode workers
    each own a namespace and publish nothing on the host.

    Same rule as :attr:`dispatcher_port` for where this default applies: the
    loader fills an unspelled key from the profile's own resolved base."""

    worker_port_stride: int = 1
    """Host-port spacing between consecutive dispatch workers.

    One is the layout's own spacing — the ``worker`` band gives each worker the
    next port up — and a facility widens it only to leave room for something
    else of its own between them. The build records the value in the worker's
    service config (host mode only) so the compose render and the host-port
    preflight derive the same ports from one declared rule instead of each
    hardcoding the step."""

    transport: DispatchTransport = "http"
    """How the dispatcher and its workers reach each other, one of
    :data:`VALID_DISPATCH_TRANSPORTS`.

    ``http`` (the default) is the dispatcher dialing a worker's own port, which
    is why the workers spend the ``worker`` band on the host network. ``bus``
    turns that around: the dispatcher binds one ZeroMQ socket at
    :attr:`bus_port`, every worker connects to it and opens no port of its own,
    and the dispatcher hands each run to the least-loaded worker. The chat
    bridges then read runs through the dispatcher's ``/worker`` facade. Keys
    are minted per container by ``osprey up``."""

    bus_port: int = layout_port_field("dispatch_bus")
    """Port the dispatcher binds its bus on, at the layout's ``dispatch_bus``
    slot. Read only when :attr:`transport` is ``bus``, and spent on the host only
    in host-network mode: on the compose bridge the workers reach it by the
    dispatcher's service name. Same default rule as :attr:`dispatcher_port`."""

    timeout_sec: int = 300
    inactivity_sec: int = 120

    max_turns: int = 25
    """How many agentic turns one dispatched run may take before the SDK stops it.

    The third budget beside :attr:`timeout_sec` and :attr:`inactivity_sec`, and
    the one that is about the WORK rather than the clock: a facility whose
    triggers ask for a multi-step investigation raises it, one that dispatches
    single-shot summaries lowers it. A trigger may still name its own
    ``max_turns``; this is what a trigger that names none is given."""

    channel_strip_prefix: str = ""
    """Leading prefix trimmed off a channel address before the dashboard shows it.

    Facilities give every address the same leading segment, which carries no
    information once the reader knows which deployment they are looking at and
    costs horizontal room in a dense trigger list. The trim reaches the trigger
    sources that carry a channel; a source that renders an interval or a bare
    name has nothing to trim and is unaffected.

    Spelled without a protocol noun deliberately: the key sits on the
    protocol-neutral dispatch block, and any later source that carries a
    channel uses this same trim."""

    network: NetworkMode = DEFAULT_NETWORK_MODE
    """Network attachment for the dispatcher and its workers, one of
    :data:`VALID_NETWORK_MODES`.

    ONE knob covers the pair: the dispatcher and the workers talk to each other
    over addresses the build emits, so a half on the compose network and a half
    on the host's could not reach each other. A ``network:`` authored directly
    on ``services.event_dispatcher`` or ``services.dispatch_worker`` is
    therefore rejected by :meth:`BuildProfile.validate` — the build writes this
    single value into both halves instead.
    """

    env: list[str] = field(default_factory=list)
    """Host environment variable NAMES both halves pass through to their
    containers, in author order.

    The same axis every other service declares as ``services.<name>.env``, and
    it lives here for the same reason ``network`` does: ``_inject_dispatch``
    writes both ``services.<half>`` blocks wholesale, so a name authored on
    either half would be dropped before it reached a container — which is why
    that spelling is refused outright.

    One knob for both halves, unlike ``network`` for a different reason: they
    are two containers of one feature reading one deployment's environment, and
    a name the dispatcher needs to see the machine is a name a worker acting on
    what it saw needs too. Names only, never values: each is emitted as a bare
    ``NAME: ${NAME}`` the deploy env chain fills in.
    """

    tier: str | None = None
    """The tier the dispatch workers run at — the name of a file in ``tiers/``
    beside ``profile.yml`` (``presets/tiers/`` when the profile is a bundled
    preset).

    ``None`` (unset) means the workers run the deployment's own render, as they
    did before the key existed. A named tier is checked by
    :func:`dispatch_tier_errors`: a dispatched run is headless, so a tier that
    lifts a base deny or turns on an approval surface is refused. The build
    records the name as ``services.dispatch_worker.tier``, never as an image
    string. The bridges carry no tier of their own: they only post to the
    dispatcher, so theirs is this one."""


def headless_refused_flags() -> tuple[str, ...]:
    """Dotted keys a tier may not turn on when the dispatch workers run it.

    Every switch door of
    :data:`~osprey.deployment.web_terminals.roster.DEPLOYMENT_EDIT_DOORS`: each
    is a surface that exists so a person can edit what the agent does, and a
    dispatched run has no person in front of it. Read off the table rather than
    restated, and imported here because that module is heavy and this one is
    read by every profile load.
    """
    from osprey.deployment.web_terminals.roster import DEPLOYMENT_EDIT_DOORS

    return tuple(door.key for door in DEPLOYMENT_EDIT_DOORS if door.is_switch)


#: The dotted key a tier lifts an inherited deny with.
_REMOVE_DENY_KEY = "claude_code.permissions.remove_deny"


def _dotted_leaves(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Every leaf of a ``config:`` mapping, keyed by its dotted path.

    A profile's ``config:`` may spell a key dotted (``web.config_panel.enabled``)
    or nested (``web: {config_panel: {enabled: ...}}``); both name the same key,
    so both are folded onto one dotted spelling here. Lists are leaves.
    """
    leaves: dict[str, Any] = {}
    for key, value in mapping.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            leaves.update(_dotted_leaves(value, f"{dotted}."))
        else:
            leaves[dotted] = value
    return leaves


#: The login→tier map the build stages into the shared containers' configs.
LOGIN_TIERS_CONFIG_KEY = "control_system.login_tiers"


def login_tiers_key_errors(config: Any) -> list[str]:
    """Refuse a ``config:`` block that spells the login→tier map the build stages.

    ``control_system.login_tiers`` is derived at build time from the roster and
    each person's render, and is written only into the staged configs of the
    shared containers (the Bluesky queue, the dispatch worker). A spelled copy
    would be a second producer of one map — and in a terminal-served render, a
    map that render was never meant to carry. Dotted and nested spellings are
    the same key.

    Args:
        config: A profile's ``config:`` block, whatever shape it parsed as.

    Returns:
        One error naming the key when the block spells it; empty otherwise.
    """
    if not isinstance(config, Mapping):
        return []
    spelled = any(
        isinstance(path, str)
        and (path == LOGIN_TIERS_CONFIG_KEY or path.startswith(f"{LOGIN_TIERS_CONFIG_KEY}."))
        for path in _dotted_leaves(config)
    )
    if not spelled:
        return []
    return [
        f"config: {LOGIN_TIERS_CONFIG_KEY} is written by the build, which derives each "
        f"login's tier from the roster in modules.web_terminals and that person's tier "
        f"or app file, and stages it only for the shared containers. Delete "
        f"{LOGIN_TIERS_CONFIG_KEY} from the profile."
    ]


def _tier_dirs(profile_dir: Path) -> list[Path]:
    """Where a tier named by ``dispatch.tier`` may live, in lookup order."""
    # Deferred: the presets module sits above this leaf in the import graph.
    from osprey.cli.build_profile_presets import _presets_dir, is_bundled_preset_dir

    if is_bundled_preset_dir(profile_dir):
        return [_presets_dir() / TIERS_DIRNAME]
    return [profile_dir / d for d in LAYER_DIRNAMES if layer_dir_kind(d) == "tier"]


def dispatch_tier_errors(
    tier: Any, profile_dir: Path, base_config: Mapping[str, Any] | None = None
) -> list[str]:
    """Why ``dispatch.tier`` may not run the dispatch workers, or ``[]`` if it may.

    The tier must name a file in ``tiers/`` (``presets/tiers/`` in preset mode),
    and its render must hold nothing a headless run could use without an
    approver: no ``claude_code.permissions.remove_deny`` (which lifts a deny the
    base sets), and none of :func:`headless_refused_flags` true. A flag the tier
    does not spell takes the deployment's own value from ``base_config``, since
    that is what the tier's render inherits. The bundled ``admin`` tier holds all
    three, so ``dispatch.tier: admin`` is refused.

    Args:
        tier: ``dispatch.tier`` as authored; ``None`` is the unset key.
        profile_dir: The profile root (the directory holding ``profile.yml``,
            or the bundled presets directory).
        base_config: The deployment's own rendered ``config.yml``, or ``None``
            when there is none to inherit from.

    Returns:
        One message per problem, each naming ``dispatch.tier``.
    """
    if tier is None:
        return []
    if not isinstance(tier, str) or not tier.strip():
        return [f"dispatch.tier must name a tier in tiers/ (got {tier!r})"]

    from osprey.cli.build_profile_document import _read_profile_document

    dirs = _tier_dirs(profile_dir)
    path = next((d / f"{tier}.yml" for d in dirs if (d / f"{tier}.yml").is_file()), None)
    if path is None:
        known = sorted({p.stem for d in dirs if d.is_dir() for p in d.glob("*.yml")})
        listed = ", ".join(known) if known else "none"
        return [
            f"dispatch.tier {tier!r} names no tier: there is no {dirs[0].name}/{tier}.yml "
            f"(tiers available: {listed})"
        ]

    document = _read_profile_document(path, f"{path.parent.name}/{path.name}")
    raw_config = document.get("config") if isinstance(document, Mapping) else None
    tier_config = _dotted_leaves(raw_config) if isinstance(raw_config, Mapping) else {}
    base = _dotted_leaves(base_config) if isinstance(base_config, Mapping) else {}

    held: list[str] = []
    lifted = tier_config.get(_REMOVE_DENY_KEY)
    if isinstance(lifted, list) and any(isinstance(e, str) and e for e in lifted):
        held.append(f"lifts a base deny ({_REMOVE_DENY_KEY})")
    for flag in headless_refused_flags():
        value = tier_config[flag] if flag in tier_config else base.get(flag)
        if value is True:
            held.append(f"enables {flag}")
    if not held:
        return []
    return [
        f"dispatch.tier {tier!r} {' and '.join(held)}: a headless run has no approver. "
        f"Name a tier that holds none of these (the bundled 'readonly'), or leave dispatch.tier "
        f"unset to run the deployment's own render"
    ]


#: Host-port distance between a two-lane deploy's first and second bluesky lane.
#:
#: ONE, because the two lanes are ADJACENT SLOTS of the port layout: ``bluesky``
#: at ``port_base + 80`` and ``bluesky_second_lane`` at ``port_base + 81``. The
#: block reserves lane 2's port up front, so the derivation has nothing to step
#: over — the neighbours the stride once had to clear sit BELOW the pair now
#: (``tiled`` at ``+70``, the ``bluesky_web`` sidecar at ``+71``).
#:
#: Lane 2's bridge port stays DERIVED (``port + SECOND_LANE_PORT_STRIDE``) rather
#: than configured, so the lane axis adds one boolean knob and not a second port
#: an author has to keep clear of the first. The cost of deriving is that an
#: absolute ``services.bluesky.port`` carries lane 2 with it, off the slot the
#: block reserved and possibly onto one it already spends — which is why
#: :meth:`BlueskyConfig.second_lane_port` re-checks the result against the layout
#: rather than trusting the offset.
SECOND_LANE_PORT_STRIDE = 1

#: Layout slots the lane pair itself owns, and so the ports a derived lane-2 port
#: may legitimately equal. ``bluesky_second_lane`` is where the derivation is
#: meant to land; ``bluesky`` is listed too because a profile that parks lane 1
#: on the block's own bluesky slot has collided with nothing by doing so.
_LANE_SLOTS = frozenset({"bluesky", "bluesky_second_lane"})


def _off_slot_refusal(slot_name: str, derived: int, lane_one_port: int) -> str:
    """Compose the refusal for a lane-2 port that landed on another layout slot.

    Args:
        slot_name: Name of the layout slot the derived port collides with.
        derived: The derived lane-2 bridge port.
        lane_one_port: ``bluesky.port`` — the override that carried the pair off
            the slots the block reserves for it.

    Returns:
        A message naming the slot in the way and both ways out: drop the
        override and take the block's reserved pair, or move that slot, named by
        its own config key where it has one.
    """
    remedy = "drop the bluesky.port override and take the block's own lane pair"
    config_key = SLOTS_BY_NAME[slot_name].config_key
    if config_key:
        remedy += f", or move {config_key} off {derived}"
    return (
        f"bluesky.second_lane derives lane 2's bridge port from lane 1's "
        f"(bluesky.port + {SECOND_LANE_PORT_STRIDE} = {derived}), and {derived} is the port "
        f"layout's {slot_name!r} slot on this deployment's block. The lanes belong on the "
        f"adjacent slots the block reserves for them; setting bluesky.port to "
        f"{lane_one_port} moved the pair onto a neighbour. To fix it, {remedy}."
    )


@dataclass
class BlueskyExternalConfig:
    """An externally-run RE Manager this deployment's bridge fronts (``bluesky.external:``).

    External-worker mode: the bridge, the bluesky-web sidecar, and the MCP
    server deploy as usual, but no queueserver, Redis, or Tiled containers are
    rendered — the plan lane attaches to a facility-run bluesky-queueserver
    that some other system owns (its RunEngine, devices, startup profile, and
    permissions are that system's). The bridge is a *client* of that manager:
    it never opens, closes, or rebuilds the worker environment, and live rows
    are unavailable unless the facility exposes a document stream (run data
    then comes from Tiled, when :attr:`tiled_uri` names one).

    Mutually exclusive with :attr:`BlueskyConfig.second_lane` and with
    :attr:`BlueskyConfig.tiled_enabled` — an external lane fronts exactly one
    external manager and reads the facility's Tiled, not its own.
    """

    zmq_control_addr: str = ""
    """The external RE Manager's 0MQ control socket, as the bridge container
    dials it (e.g. ``tcp://qserver-host:60615``). Required. ``localhost`` here
    is the *container's* loopback — name the manager's host as this
    deployment's containers reach it."""

    zmq_public_key_env: str | None = None
    """Name of the environment variable (project ``.env``) holding the external
    manager's CURVE public key. TREAT THAT KEY AS A SECRET: upstream's client
    authenticates with a fixed package-shipped keypair and the manager runs
    CURVE with no client allowlist, so the server public key alone authorizes
    driving the queue. The variable is referenced with a ``:?`` guard — an
    unset value fails the deploy rather than silently downgrading the control
    socket to plaintext."""

    insecure_plaintext: bool = False
    """Explicit acknowledgment that the external manager runs its control
    socket UNENCRYPTED. Required (``true``) whenever
    :attr:`zmq_public_key_env` is unset — attaching to a plaintext manager is
    the facility's call to make, never a silent default. With OSPREY's own
    deployed worker, plaintext is not a supported mode at all; an external
    manager is a different trust domain (typically a facility control network)
    and its transport posture is owned there."""

    tiled_uri: str | None = None
    """The facility Tiled server the bridge reads run data from (e.g.
    ``http://qserver-host:8000``), when the facility persists documents to
    one. ``None`` leaves the bridge without a durable read path — queue and
    status still work; ``GET /runs/{id}/data`` will not."""

    tiled_api_key_env: str | None = None
    """Name of the environment variable holding the facility Tiled API key.
    Only meaningful with :attr:`tiled_uri`; ``None`` connects without a key
    (a Tiled served with ``--public``)."""

    parameter_schemas: dict[str, str] = field(default_factory=dict)
    """Facility-published JSON Schemas grafted onto external plan parameters.

    Key: ``"<plan_name>.<parameter_name>"``; value: profile-relative path to a
    JSON Schema file (an absolute path is operator-owned and mounted verbatim).
    The external manager *describes* its parameters but publishes no typed
    model, so a document-shaped parameter (e.g. GEECS's
    ``geecs_scan_request_plan.request``, a ``ScanRequest``) renders as one
    opaque field. A facility that exports its request schema (e.g.
    ``ScanRequest.model_json_schema()`` committed as an artifact, the same
    discipline as a generated channel database) names it here; the bridge
    grafts it onto that parameter in ``GET /plans`` — its ``$defs`` hoisted to
    the top level so internal ``$ref``\\ s stay valid — and the panel renders a
    real nested form. Files are validated (existing, parseable JSON) at build
    time and mounted read-only into the bridge container."""


@dataclass
class BlueskyConfig:
    """Bluesky bridge configuration for a build profile (opt-in via the ``bluesky:`` key).

    Consumed by the build pipeline's bluesky-injection step, which deploys one
    ``bluesky_bridge`` service per PLAN LANE (see NAMING-ADDENDUM.md: deploy key
    ``bluesky``, env var ``BLUESKY_LAUNCH_TOKEN``, MCP server name ``bluesky``).
    A profile gets one lane unless it opts into :attr:`second_lane`.
    The authored ports are validated by :meth:`BuildProfile.validate`; lane 2's
    is derived and validated by :meth:`second_lane_port`.
    """

    port: int = layout_port_field("bluesky")
    """Host port lane 1's bridge publishes, at the layout's ``bluesky`` slot.

    The default is that slot at the layout's own base; a profile that leaves the
    key unspelled is filled by the loader from the base it resolved."""

    tiled_enabled: bool = False

    tiled_port: int = layout_port_field("tiled")
    """Host port the tiled data server publishes, at the layout's ``tiled``
    slot, filled from the profile's resolved base when left unspelled. Tiled is
    shared, so it stays on lane 1 even in a two-lane deploy."""

    second_lane: bool = False
    """Render a SECOND plan lane — one full bluesky stack per control-system
    target — instead of the single stack every build rendered before this field.

    Opt-in, and default ``False`` on purpose: a single-lane deployment is what
    every existing project has, and leaving this off renders byte-for-byte the
    ``services.bluesky`` block it rendered before. Such a deployment is still
    correct under the run-time target switch — it simply refuses ``queue_add`` /
    ``queue_start`` while the control target differs from the deployment
    baseline, which is what lets the Bluesky track ship separately from the
    controls track.

    Set ``True`` and the build renders two SIBLING service blocks: lane 1 stays
    ``services.bluesky`` and serves the deployment default target, and lane 2
    lands at ``services.bluesky_va`` or ``services.bluesky_live`` — named for the
    target it serves, never for its index. Lane identity is fixed at render
    time; the bridge never learns the deployment's current target. Lane 2 gets
    its own bridge port (:meth:`second_lane_port`); tiled is the one shared
    component and stays on lane 1 only.

    Which pair the two lanes serve is DERIVED from the deployment baseline
    (``control_system.type``): a ``live`` or ``standin`` baseline gets ``va`` as
    its second lane, and a ``va`` baseline gets ``live``. A ``mock`` or
    ``doocs`` baseline has no second target to serve, and the injection refuses
    rather than rendering a lane that leads nowhere.
    """
    plan_dir: str | None = None
    """Optional host directory of facility plan files (Task 1.4),
    bind-mounted read-only into the bridge container and surfaced to the
    plan loader as a ``BLUESKY_PLAN_DIRS`` (facility-tier) layer — see
    ``plan_loader.py``. ``None`` (default) deploys the bridge with no
    facility plan directory, matching every prior bluesky-only build.
    """
    excluded_plans: list[str] = field(default_factory=list)
    """Named plans to hide from the agent while the bluesky server stays
    enabled (dev/local convenience). Production uses the
    ``BLUESKY_EXCLUDED_PLANS`` env var instead.
    """
    device_page_size: int = 500
    """How many devices one page of the bridge's device listing carries.

    ONE number bounds both halves of the same contract: the page size the
    bridge's ``GET /devices`` returns, and the inline threshold in the body of
    its ``400`` refusal for an unknown device — below that count the refusal
    spells the addressable devices out, above it the caller is pointed at the
    paged listing instead. Keeping them the same number means a facility never
    tunes one against the other.

    Authored per facility, because "how many devices is too many to read in one
    breath" is a property of the facility's device file, not of OSPREY. The
    default is deliberately generous: a deployment whose device file is smaller
    than this never sees a second page and never sees a truncated refusal.

    At the default value this key renders NOTHING into ``config.yml`` or the
    compose file — the rendered deployment carries the key only when a profile
    authors a value that differs, and the bridge falls back to the same default
    when the env var is absent.
    """

    settle_timeout_s: float = 5.0
    """How long a plan write waits for the readback to reach its demand.

    ``ConnectorSettable.set()`` writes the setpoint, then polls the readback
    channel until it arrives within :attr:`settle_tolerance` — or until this
    budget runs out, at which point the move raises and the RunEngine aborts.
    Fail-closed by construction: raising this key gives a slow device more
    room, and never turns an unsettled move into a successful one.

    Authored per facility because settling time is a property of the DEVICES a
    plan drives — an aliased software setpoint returns immediately, a magnet or
    an insertion-device gap does not.

    At the default value this key renders NOTHING into the compose file, and
    the bridge falls back to the same default when the env var is absent.
    """

    settle_tolerance: float = 1e-9
    """The floor on how close the readback must come to the demand to count as settled.

    An ABSOLUTE bound on ``abs(readback - demand)``, the same for every device.
    The default is a float-noise bound: the floor for a setpoint/readback pair
    kept in exact software sync. A device whose readback declares motion in
    the facility settles within that motion's band where the band is wider;
    this value is the floor under it.

    At the default value this key renders NOTHING into the compose file, and
    the bridge falls back to the same default when the env var is absent.
    """

    live_max_runs: int = 50
    """How many run buffers the bridge keeps in memory, oldest evicted first.

    This is what lets a completed run's data stay readable after the run ends.
    Authored per facility because how many runs are worth holding is a property
    of how a facility uses the data — and of how much memory the deployment
    host has.

    At the default value this key renders NOTHING into the compose file, and
    the bridge falls back to the same default when the env var is absent.
    """

    live_max_bytes_per_run: int = 20_000_000
    """How many bytes of one run's values the bridge holds in memory before
    the run's buffer stops growing, each number counted at 32 bytes.

    A safety valve against a runaway plan or a wide array reading, not a
    normal-case limit: rows past the cap are still COUNTED, so the run-data
    route keeps reporting the true total over a truncated buffer.

    At the default value this key renders NOTHING into the compose file, and
    the bridge falls back to the same default when the env var is absent.
    """

    external: BlueskyExternalConfig | None = None
    """Attach this lane to an externally-run RE Manager instead of deploying
    one (``bluesky.external:``) — see :class:`BlueskyExternalConfig`. ``None``
    (default) deploys the full stack exactly as every prior build did."""

    def second_lane_port(self, base: int | None = None) -> int:
        """Host port lane 2's bridge publishes, derived from lane 1's.

        Derived rather than configured (see :data:`SECOND_LANE_PORT_STRIDE`) —
        but derived is not the same as unchecked. Left alone, the derivation
        lands exactly on the ``bluesky_second_lane`` slot the block reserves for
        it. What can move it is an ABSOLUTE ``services.bluesky.port``: lane 2
        rides along, off its reserved slot and possibly onto a port the block
        already spends. So the result is re-tested against the whole layout at
        the base this deployment resolved, and against :attr:`tiled_port`, the
        one neighbour an author may move on its own.

        Raising is the point: the alternative is a rendered compose file whose
        services fight over a port, which surfaces as a container that will not
        start long after the build reported success.

        Only the LAYOUT's slots are checked here — one port per slot, at the
        first index of a band. A collision with a port this particular profile
        spends is :meth:`BuildProfile.validate`'s sweep to report, which knows
        which services the profile actually deploys.

        Args:
            base: The base the deployment resolved from ``deployment.port_base``
                — for a caller holding a raw profile, what
                ``build_profile_load._profile_port_base`` returns. ``None``
                means :data:`~osprey.port_layout.DEFAULT_PORT_BASE`, which is
                right only when there is no config to resolve.

        Returns:
            The derived lane-2 bridge port.

        Raises:
            ValueError: If the derived port leaves the valid range, collides
                with the tiled port this profile publishes, or lands on another
                slot of the deployment's block; or if ``base`` is outside the
                range a block can start at.
        """
        derived = self.port + SECOND_LANE_PORT_STRIDE
        if not 1 <= derived <= 65535:
            raise ValueError(
                f"bluesky.second_lane needs a second bridge port at "
                f"bluesky.port + {SECOND_LANE_PORT_STRIDE} = {derived}, which is outside "
                f"1..65535; lower bluesky.port (currently {self.port})"
            )
        if self.tiled_enabled and derived == self.tiled_port:
            raise ValueError(
                f"bluesky.second_lane needs a second bridge port at "
                f"bluesky.port + {SECOND_LANE_PORT_STRIDE} = {derived}, which is already "
                f"bluesky.tiled_port; move bluesky.tiled_port or bluesky.port"
            )
        ports = layout_ports(DEFAULT_PORT_BASE if base is None else base)
        for slot_name, slot_port in ports.items():
            if slot_port != derived or slot_name in _LANE_SLOTS:
                continue
            raise ValueError(_off_slot_refusal(slot_name, derived, self.port))
        return derived


@dataclass
class VAConfig:
    """Virtual Accelerator soft-IOC configuration for a build profile (opt-in
    via the ``virtual_accelerator:`` key).

    Consumed by the build pipeline's VA-injection step to deploy the
    ``virtual_accelerator`` service (compose service ``virtual-accelerator``,
    container ``<project>-virtual-accelerator``), plus a second copy of it on
    ``live_standin`` when that port is set. Ports are validated by
    :meth:`BuildProfile.validate`.
    """

    port: int = 5064
    """Channel Access TCP port the soft-IOC serves PVs on (see
    src/osprey/services/virtual_accelerator/entrypoint.py's run contract)."""

    live_standin: int | None = None
    """Channel Access TCP port for a second copy of the soft-IOC, stood up as the
    deployment's THIRD control target (``standin``) so operators rehearse the
    write ritual against something that cannot move a magnet. ``live`` is
    untouched either way — it stays whatever the facility's ``epics:`` block
    names — so this key adds a target rather than replacing one. Absent (the
    default) means the deployment has no stand-in and only two targets.

    A profile normally writes ``live_standin: true`` and lets the loader place
    the stand-in at the layout's ``va_standin`` slot on the deployment's own
    base; the field stays an ``int | None`` because a facility may still name an
    absolute port, and every consumer downstream reads one number either way."""

    pva_port: int | None = None
    """pvAccess TCP port virtual-accelerator instance 1 publishes its model
    surface on. Absent (the default) leaves the compose template's own default,
    the pvAccess protocol port :data:`~osprey.port_layout.PVA_DEFAULT_PORT`.
    Like ``port`` it is outside the deployment's port block, so a second
    deployment on one host that runs a virtual accelerator names its own here."""


@dataclass
class BlueskyWebConfig:
    """Scan-bluesky-web sidecar configuration for a build profile (opt-in via the
    ``bluesky_web:`` key).

    Consumed by the build pipeline's bluesky-web-injection step
    (``_inject_bluesky_web`` in ``build_cmd.py``) to deploy the single
    ``bluesky_web`` FastAPI sidecar (compose service ``bluesky-web``) that
    serves the three operator web panels (``plan``, ``results``,
    ``health``) and read-proxies the bluesky bridge. Port is validated
    by :meth:`BuildProfile.validate`.
    """

    port: int = layout_port_field("bluesky_web")
    """Host/container port the sidecar's uvicorn process binds and publishes
    (see ``templates/services/bluesky_web/docker-compose.yml.j2``), at the
    layout's ``bluesky_web`` slot — filled from the profile's resolved base when
    the key is left unspelled."""


@dataclass
class OptimizerConfig:
    """Optimizer service configuration for a build profile (opt-in via the
    ``optimizer:`` key).

    Consumed by the build pipeline's optimizer-injection step
    (``_inject_optimizer`` in ``build_cmd.py``) to deploy the optimizer API
    (compose service ``optimizer``) and its Redis job store. Validated by
    :meth:`BuildProfile.validate`.
    """

    port: int = layout_port_field("optimizer")
    """Host/container port the optimizer API's uvicorn process binds and
    publishes, at the layout's ``optimizer`` slot — filled from the profile's
    resolved base when the key is left unspelled."""

    environments_dir: str | None = None
    """Optional host directory of optimizer environment files (YAML),
    bind-mounted read-only into the service at ``/app/environments``. ``None``
    (default) deploys the service with no environment files, so only installed
    environment plugins are offered."""


@dataclass
class OptimizerWebConfig:
    """Optimizer-web sidecar configuration for a build profile (opt-in via the
    ``optimizer_web:`` key, beside an ``optimizer:`` block).

    Consumed by the build pipeline's optimizer-web-injection step
    (``_inject_optimizer_web`` in ``build_cmd.py``) to deploy the FastAPI
    sidecar (compose service ``optimizer-web``) that serves the OPTIMIZER panel
    and relays to the optimizer service: the panel where a person starts the
    run an agent drafted. Validated by :meth:`BuildProfile.validate`.
    """

    port: int = layout_port_field("optimizer_web")
    """Host/container port the sidecar's uvicorn process binds and publishes,
    at the layout's ``optimizer_web`` slot — filled from the profile's resolved
    base when the key is left unspelled."""


@dataclass
class ChangeProposalsConfig:
    """Change-proposals service configuration for a build profile (opt-in via the
    ``change_proposals:`` key).

    Consumed by the build pipeline's change-proposals-injection step
    (``_inject_change_proposals`` in ``build_injectors.py``) to deploy the
    service (compose service ``change-proposals``) that opens a deployment's
    accepted settings changes as one pull request, and to declare its panel
    entry in the admin access levels' renders only. Its forge is named in the
    deployment's ``.env`` (``CHANGE_PROPOSALS_*``). Validated by
    :meth:`BuildProfile.validate`.
    """

    port: int = layout_port_field("change_proposals")
    """Host/container port the service's uvicorn process binds and publishes on
    loopback, at the layout's ``change_proposals`` slot — filled from the
    profile's resolved base when the key is left unspelled."""


def optimizer_errors(optimizer: OptimizerConfig) -> list[str]:
    """What is wrong with an ``optimizer:`` block, one message per problem."""
    errors: list[str] = []
    if not (1 <= optimizer.port <= 65535):
        errors.append(f"optimizer.port must be in 1..65535 (got {optimizer.port})")
    return errors


@dataclass
class NextcloudBridgeProfileConfig:
    """Nextcloud Talk bridge configuration for a build profile (opt-in via the
    ``nextcloud_bridge:`` key).

    Consumed by the build pipeline's nextcloud-bridge-injection step
    (``_inject_nextcloud_bridge`` in ``build_cmd.py``) to deploy the single
    ``nextcloud_bridge`` service — an outbound-only poller that ingests Talk
    mentions and dispatches them through the event-dispatch pair, so the block
    is only meaningful alongside a ``dispatch:`` block.

    Talk room tokens and bot credentials are deliberately *not* profile fields:
    ``NEXTCLOUD_ROOMS``, ``NEXTCLOUD_BOT_ACCOUNT`` and
    ``NEXTCLOUD_APP_PASSWORD`` are user-supplied runtime env (declared via
    ``env.required``), never baked into a build. Validated by
    :meth:`BuildProfile.validate`.
    """

    trigger: str = "nextcloud-question"
    """Dispatcher trigger the bridge fires (``POST /webhook/{trigger}``),
    rendered as ``DISPATCH_TRIGGER`` in the service's compose template.

    This default is the ONLY place the ``nextcloud-question`` name is defaulted:
    the runtime config's ``from_env`` applies no trigger default, so a
    hand-rolled (non-build) deployment still fails loudly on a missing trigger
    rather than silently firing a name nobody declared. The value must name a
    trigger declared in the ``dispatch.triggers`` file.
    """

    mentions: bool = True
    """Whether the bridge turns the agent's ``<@ID>`` into a real @mention of a
    room participant, rendered as ``NEXTCLOUD_MENTIONS`` in the service's compose
    template. This default is the one place the build-side default lives.
    """


@dataclass
class GChatBridgeProfileConfig:
    """Google Chat bridge configuration for a build profile (opt-in via the
    ``gchat_bridge:`` key).

    Consumed by the build pipeline's gchat-bridge-injection step
    (``_inject_gchat_bridge`` in ``build_cmd.py``) to deploy the single
    ``gchat_bridge`` service — a Pub/Sub subscriber that ingests Google Chat
    messages and dispatches them through the event-dispatch pair, so the block
    is only meaningful alongside a ``dispatch:`` block.

    The Google credentials and destinations are deliberately *not* profile
    fields: ``GCHAT_SA_KEY``, ``GCHAT_SUBSCRIPTION``, ``GCHAT_APP_ID`` and the
    optional artifact-publishing pair ``GCS_BUCKET``/``GCS_PROJECT`` are
    user-supplied runtime env (declared via ``env.required``), never baked into
    a build. Validated by :meth:`BuildProfile.validate`.
    """

    trigger: str = "gchat-question"
    """Dispatcher trigger the bridge fires (``POST /webhook/{trigger}``),
    rendered as ``DISPATCH_TRIGGER`` in the service's compose template.

    This default is the ONLY place the ``gchat-question`` name is defaulted:
    the runtime config's ``from_env`` applies no trigger default, so a
    hand-rolled (non-build) deployment still fails loudly on a missing trigger
    rather than silently firing a name nobody declared. The value must name a
    trigger declared in the ``dispatch.triggers`` file.
    """

    mentions: bool = True
    """Whether the bridge turns the agent's ``<@ID>`` into a real @mention of a
    space member, rendered as ``GCHAT_MENTIONS`` in the service's compose
    template. This default is the one place the build-side default lives.
    """

    progress_card: bool = True
    """Whether the bridge's ack becomes a card that shows what the run is doing
    until the answer arrives, rendered as ``GCHAT_PROGRESS_CARD`` in the
    service's compose template. This default is the one place the build-side
    default lives.
    """


@dataclass
class TeamsBridgeProfileConfig:
    """Microsoft Teams bridge configuration for a build profile (opt-in via the
    ``teams_bridge:`` key).

    Consumed by the build pipeline's teams-bridge-injection step
    (``_inject_teams_bridge`` in ``build_cmd.py``) to deploy the single
    ``teams_bridge`` service — a Service Bus queue consumer that ingests the
    Teams messages an Azure Functions relay enqueues and dispatches them
    through the event-dispatch pair, so the block is only meaningful alongside
    a ``dispatch:`` block.

    The Azure credentials and destinations are deliberately *not* profile
    fields: ``TEAMS_APP_ID``, ``TEAMS_APP_SECRET``, ``TEAMS_TENANT_ID``,
    ``TEAMS_SERVICEBUS_CONNECTION_STRING``, ``TEAMS_SERVICEBUS_QUEUE``, the
    optional ``TEAMS_CLOUD`` and the optional file-sharing pair
    ``TEAMS_FILES_DRIVE_ID``/``TEAMS_FILES_FOLDER`` are user-supplied runtime env
    (declared via ``env.required``), never baked into a build. Validated by
    :meth:`BuildProfile.validate`.
    """

    trigger: str = "teams-question"
    """Dispatcher trigger the bridge fires (``POST /webhook/{trigger}``),
    rendered as ``DISPATCH_TRIGGER`` in the service's compose template.

    This default is the ONLY place the ``teams-question`` name is defaulted:
    the runtime config's ``from_env`` applies no trigger default, so a
    hand-rolled (non-build) deployment still fails loudly on a missing trigger
    rather than silently firing a name nobody declared. The value must name a
    trigger declared in the ``dispatch.triggers`` file.
    """

    mentions: bool = True
    """Whether the bridge turns the agent's ``<@ID>`` into a real @mention of a
    conversation member, rendered as ``TEAMS_MENTIONS`` in the service's compose
    template. This default is the one place the build-side default lives.
    """


@dataclass
class SlackBridgeProfileConfig:
    """Slack bridge configuration for a build profile (opt-in via the
    ``slack_bridge:`` key).

    Consumed by the build pipeline's slack-bridge-injection step
    (``_inject_slack_bridge`` in ``build_cmd.py``) to deploy the single
    ``slack_bridge`` service — a Socket Mode client that ingests the Slack
    messages addressed to the bot and dispatches them through the
    event-dispatch pair, so the block is only meaningful alongside a
    ``dispatch:`` block.

    The Slack credentials are deliberately *not* profile fields: the bot token
    ``SLACK_BOT_TOKEN`` (``xoxb-…``) and the app-level Socket Mode token
    ``SLACK_APP_TOKEN`` (``xapp-…``) are user-supplied runtime env (declared
    via ``env.required``), never baked into a build. Validated by
    :meth:`BuildProfile.validate`.
    """

    trigger: str = "slack-question"
    """Dispatcher trigger the bridge fires (``POST /webhook/{trigger}``),
    rendered as ``DISPATCH_TRIGGER`` in the service's compose template.

    This default is the ONLY place the ``slack-question`` name is defaulted:
    the runtime config's ``from_env`` applies no trigger default, so a
    hand-rolled (non-build) deployment still fails loudly on a missing trigger
    rather than silently firing a name nobody declared. The value must name a
    trigger declared in the ``dispatch.triggers`` file.
    """

    mentions: bool = True
    """Whether the bridge turns the agent's ``<@ID>`` into a real @mention of a
    channel member, rendered as ``SLACK_MENTIONS`` in the service's compose
    template. This default is the one place the build-side default lives.
    """
