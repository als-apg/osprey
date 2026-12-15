"""ARIEL Web Interface - FastAPI Application.

A production-grade web interface for ARIEL (Agentic Retrieval Interface
for Electronic Logbooks), providing search, browsing, and entry creation
for scientific logbook data.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates

from osprey.interfaces._app_setup import configure_interface_app
from osprey.interfaces.vendor import vendor_url
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from osprey.interfaces.web_terminal.config_view import PrivilegeGates

logger = get_logger("ariel")

STATIC_DIR = Path(__file__).parent / "static"

# ``index.html`` is rendered rather than served verbatim so it can name marked
# and DOMPurify through ``vendor_url()``: the CDN by default, the locally
# fetched ``static/vendor/`` copy under ``OSPREY_OFFLINE``. Only a template can
# make that choice at request time.
templates = Jinja2Templates(directory=str(STATIC_DIR))
templates.env.globals["vendor_url"] = vendor_url

#: Seconds the web app's start-up gives the ARIEL store to answer. A store that
#: stays silent past it ends start-up, so the process exits on that line rather
#: than idling until its container's health check gives up.
_STORE_DEADLINE_S = 30.0

#: The panel starts on every one of these; they only describe how much of it
#: works. ``ok`` — the config parsed clean; ``configuration_warning`` — the
#: config parsed and the service can run, but a key is wrong;
#: ``configuration_invalid`` — the config did not parse, the facility
#: vocabulary it asked for could not be loaded, or semantic search is enabled
#: for a model the database has no embedding table for, so search is dead.
CONFIG_STATUS_OK = "ok"
CONFIG_STATUS_WARNING = "configuration_warning"
CONFIG_STATUS_INVALID = "configuration_invalid"

#: Remedies are derived from the error class, never written per call site, so
#: the banner, ``/api/capabilities`` and the UI name the same operator action.
REMEDY_NO_CONFIG_FILE = "set CONFIG_FILE to this deployment's config.yml, then restart"

#: Legacy container mount point, kept as a last resort before the working
#: directory. Nothing in the shipped image writes a config here — the project
#: lands at ``/app/<project>/`` — so it names only a hand-authored mount, and it
#: is searched after ``CONFIG_FILE`` so an explicitly declared config always
#: wins over one somebody left mounted.
_CONTAINER_CONFIG_PATH = Path("/app/config.yml")
REMEDY_NAMED_KEY = (
    "fix the named key under `config:` in profile.yml, run `osprey build` and restart"
)

#: ``/health`` messages. Fixed sentences: the page answers without a
#: credential, so it never carries a driver's error text, which can name the
#: store's host, port or login. ``osprey ariel status`` and the signed-in
#: ``/api/status`` carry the error itself.
HEALTH_OK = "ARIEL service healthy"
HEALTH_NO_SERVICE = "Database unavailable — drafts, UI, and settings work"
HEALTH_STORE_NOT_ANSWERING = (
    "Database is not answering status queries; run osprey ariel status for the error"
)


def _find_config_file(config_path: str | Path | None) -> Path | None:
    """Return the config file this panel reads, without reading it.

    The candidates, in order: *config_path*, ``CONFIG_FILE``,
    :data:`_CONTAINER_CONFIG_PATH`, then ``config.yml`` in the working
    directory. The first that exists and is a regular file wins.

    Args:
        config_path: Optional explicit path to config file.

    Returns:
        The first candidate that is a regular file, or None when none is.
    """
    candidates = [
        Path(config_path) if config_path else None,
        Path(os.environ.get("CONFIG_FILE", "")) if os.environ.get("CONFIG_FILE") else None,
        _CONTAINER_CONFIG_PATH,
        Path("config.yml"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists() and candidate.is_file():
            return candidate
    return None


def load_ariel_config_with_path(
    config_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Load ARIEL configuration from config.yml, reporting the file it came from.

    Looks for config in:
    1. Provided config_path argument
    2. ``CONFIG_FILE`` environment variable
    3. :data:`_CONTAINER_CONFIG_PATH` (a hand-authored container mount)
    4. Current directory config.yml

    ``CONFIG_FILE`` outranks the mount: it is what a deployment declares, and
    the shipped image puts its config at ``/app/<project>/config.yml`` rather
    than at the mount point, so a file at that path can only be one somebody
    left behind.

    The DSN is resolved by
    :func:`osprey.services.ariel_search.config.resolve_ariel_dsn`, which reads
    the ``ARIEL_DATABASE_HOST`` and ``ARIEL_DATABASE_PORT`` overrides for
    Docker networking — but only where the DSN is derived from
    ``services.postgresql``. A DSN written out in ``ariel.database.uri`` is
    loaded verbatim.

    The path matters as much as the dictionary: a relative
    ``ariel.vocabulary.path`` resolves against the directory of the file that
    was actually read, and the settings editor writes back to it.

    Args:
        config_path: Optional explicit path to config file.

    Returns:
        Tuple of the ARIEL configuration dictionary and the resolved path of
        the config.yml it was read from.

    Raises:
        RuntimeError: If no config file is found.
    """
    path = _find_config_file(config_path)
    if path is None:
        raise RuntimeError(
            "No config.yml found. Set the CONFIG_FILE environment variable to this "
            f"deployment's config.yml, or mount one at {_CONTAINER_CONFIG_PATH}"
        )

    logger.info(f"Loading config from {path}")
    with open(path) as f:
        # resolve_env_vars matches the framework's ConfigBuilder
        # behavior (load_osprey_config): a DSN written out in config.yml
        # may carry a ${ARIEL_DB_PASSWORD:-ariel} placeholder that must
        # expand here too, or the web interface would hand psycopg a
        # literal `${…}` password.
        from osprey_connectors.config import resolve_env_vars

        config = resolve_env_vars(yaml.safe_load(f))
        ariel_config = config.get("ariel", {})
        services = config.get("services") or {}

    if ariel_config:
        # One rung owns the store address. `resolve_ariel_dsn` derives
        # the DSN from `services.postgresql` and applies the container
        # overrides itself, so the panel does no surgery on the result:
        # a project that wrote its own `uri` pointing at a database it
        # does not run keeps reaching that one.
        from osprey.port_layout import resolve_port_base
        from osprey.services.ariel_search.config import resolve_ariel_dsn

        database = ariel_config.get("database") or {}
        database["uri"] = resolve_ariel_dsn(
            ariel_config,
            services.get("postgresql") or {},
            base=resolve_port_base(config),
        )
        ariel_config["database"] = database

    return ariel_config, path


def load_ariel_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load ARIEL configuration from config.yml.

    Thin delegation to :func:`load_ariel_config_with_path` for callers that do
    not need the file the configuration came from.

    Args:
        config_path: Optional explicit path to config file.

    Returns:
        ARIEL configuration dictionary.

    Raises:
        RuntimeError: If no config file is found.
    """
    return load_ariel_config_with_path(config_path)[0]


def _derive_config_status(
    config_errors: list[str],
    *,
    vocabulary_errors: list[str],
    parse_failed: bool,
    config_found: bool,
) -> tuple[str, str | None]:
    """Classify configuration errors and derive the matching operator remedy.

    Two classes, because they degrade different things: a config that did not
    parse at all, or a facility vocabulary that could not be loaded, kills the
    search path (``configuration_invalid``); a pre-existing ``validate()``
    error leaves a working service and only warns (``configuration_warning``).
    The remedy follows from the class, so no surface writes its own.

    Args:
        config_errors: Every error to report, in the order they were collected.
        vocabulary_errors: The vocabulary subset of ``config_errors``.
        parse_failed: Whether loading or parsing raised.
        config_found: Whether a config.yml was discovered at all.

    Returns:
        Tuple of the status string and the derived remedy (None when ok).
    """
    if not config_errors:
        return CONFIG_STATUS_OK, None
    if vocabulary_errors:
        from osprey.services.ariel_search.exceptions import VocabularyError

        return CONFIG_STATUS_INVALID, VocabularyError.remedy
    if not config_found:
        return CONFIG_STATUS_INVALID, REMEDY_NO_CONFIG_FILE
    if parse_failed:
        return CONFIG_STATUS_INVALID, REMEDY_NAMED_KEY
    return CONFIG_STATUS_WARNING, REMEDY_NAMED_KEY


@dataclass(frozen=True)
class _ConfigState:
    """Everything the panel knows about its configuration before it opens a socket.

    Attributes:
        config: The parsed ``ARIELConfig``, or None when loading or parsing
            raised. A None here is what stops the database attempt.
        path: The config.yml actually read, or None when none was found. Routes
            resolve config-relative paths against its directory and the settings
            editor writes back to it.
        errors: Every error to report, in the order they were collected.
        status: One of the ``CONFIG_STATUS_*`` values.
        remedy: The class-derived operator action, None when ok.
        config_panel_enabled: Whether ``web.config_panel.enabled`` leaves the
            Config panel reachable on this deployment.
        config_unreadable_path: The config file that exists but could not be
            read, which closed the Config panel, or None.
    """

    config: Any
    path: Path | None
    errors: list[str]
    status: str
    remedy: str | None
    config_panel_enabled: bool = False
    config_unreadable_path: Path | None = None


def _resolve_privilege_gates(config_path: Path | None) -> PrivilegeGates:
    """Resolve this deployment's privilege gates out of the file this panel found.

    ``web.config_panel.enabled`` is one key with one meaning across both
    surfaces, so this delegates to the Web Terminal's own
    :func:`~osprey.interfaces.web_terminal.config_view.resolve_privilege_gates`: one
    reader of one key on both surfaces. A value written as a ``${VAR}``
    reference expands here exactly as it does there, and an unset reference
    with no default is uninterpretable on both.

    No file found means the shipped defaults, read out of nothing. The gates
    are closed on a resolved file that cannot be read, whether or not the
    ARIEL load of the same file then fails.

    Args:
        config_path: The config file this panel found, or None when none was.

    Returns:
        The gates, and the unreadable file when there is one.
    """
    from osprey.interfaces.web_terminal.config_view import resolve_privilege_gates

    return resolve_privilege_gates(config_path)


def _resolve_config_state(config_path: str | Path | None) -> _ConfigState:
    """Load, parse, validate and classify the configuration.

    Kept out of the lifespan and out of the database attempt on purpose: a
    broken config.yml must not be reported as an unreachable database, and it
    must not stop the panel from starting — the settings editor is how the
    operator repairs it. Nothing here raises; every failure becomes an entry in
    ``errors`` and a status a surface can render.

    Args:
        config_path: Explicit config file to read, or None for the search order
            :func:`load_ariel_config_with_path` implements.

    Returns:
        The classified state, ready to publish on ``app.state``.
    """
    ariel_config: Any = None
    resolved_path: Path | None = None
    parse_failed = False
    # The gates follow the file that exists, even when the ARIEL load of it
    # then fails: a broken file must close the panel, not open it at defaults.
    config_file = _find_config_file(config_path)
    gates = _resolve_privilege_gates(config_file)
    try:
        from osprey.services.ariel_search import ARIELConfig

        # load_ariel_config_with_path has already resolved the DSN (and applied
        # the container host override to it), so the section carries an explicit
        # `database.uri` by the time it is parsed here.
        config_dict, resolved_path = load_ariel_config_with_path(config_path)
        ariel_config = ARIELConfig.from_dict(config_dict, config_dir=resolved_path.parent)
        config_errors = list(ariel_config.validate())
    except Exception as e:
        parse_failed = True
        ariel_config = None
        config_errors = [str(e)]

    if gates.config_unreadable_path is not None:
        from osprey.interfaces.web_terminal.config_view import unreadable_config_refusal

        config_errors.insert(0, unreadable_config_refusal(gates.config_unreadable_path))

    # A test-double config is not a list — only a real list counts as
    # vocabulary errors, so the classification cannot misfire on one.
    raw_vocabulary_errors = getattr(ariel_config, "vocabulary_errors", None)
    vocabulary_errors = raw_vocabulary_errors if isinstance(raw_vocabulary_errors, list) else []

    status, remedy = _derive_config_status(
        config_errors,
        vocabulary_errors=vocabulary_errors,
        parse_failed=parse_failed,
        config_found=resolved_path is not None,
    )
    return _ConfigState(
        config=ariel_config,
        path=resolved_path,
        errors=config_errors,
        status=status,
        remedy=remedy,
        config_panel_enabled=gates.config_panel_enabled,
        config_unreadable_path=gates.config_unreadable_path,
    )


def _config_banner(status: str, config_errors: list[str], remedy: str | None) -> str:
    """Render the configuration banner logged at startup.

    Deliberately distinct from the database banner: an operator reading the log
    must be able to tell a broken config.yml from an unreachable database.

    Args:
        status: One of the ``CONFIG_STATUS_*`` values.
        config_errors: The errors to list.
        remedy: The derived operator action.

    Returns:
        The multi-line banner text.
    """
    if status == CONFIG_STATUS_INVALID:
        headline = "CONFIGURATION INVALID"
        impact = (
            "  STILL WORKING: Web UI, drafts, config/settings endpoints\n  NOT WORKING:   Search\n"
        )
    else:
        headline = "CONFIGURATION WARNING"
        impact = "  The panel is running; the named key is not doing what it says.\n"
    listed = "\n".join(f"    {error}" for error in config_errors)
    return (
        "\n"
        "============================================================\n"
        f"  ARIEL: {headline} — {len(config_errors)} errors\n"
        "============================================================\n"
        f"{listed}\n"
        "\n"
        f"{impact}"
        f"\n  Remedy: {remedy}\n"
        "============================================================"
    )


def _create_lifespan(config_path: str | Path | None = None):
    """Create a lifespan context manager with the given config path.

    Args:
        config_path: Optional path to config file.

    Returns:
        Async context manager for FastAPI lifespan.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Manage application lifecycle.

        Initialize ARIEL service on startup, cleanup on shutdown.
        Gracefully degrades when the database refuses — the web UI, draft
        routes, config/settings endpoints still work. A database that does not
        answer within :data:`_STORE_DEADLINE_S` ends start-up instead: every
        later request would wait on the same store.

        Raises:
            StoreSilentError: The store did not answer within the deadline.
        """
        logger.info("Starting ARIEL Web Interface...")

        # Resolved before any database work, and never raising, so a broken
        # config.yml cannot be reported as an unreachable database.
        state = _resolve_config_state(config_path)
        ariel_config = state.config

        # Set on BOTH paths, so every route can read them with getattr. The
        # error list, status and remedy are written once, after the service
        # opens, because the host can contradict the configuration too.
        app.state.config_path = state.path
        app.state.ariel_config = state.config
        config_errors = list(state.errors)
        config_status = state.status
        config_remedy = state.remedy

        # `web.config_panel.enabled: false` takes the settings editor's SERVER
        # surface away, not just its entry in the display menu: GET and PUT
        # /api/config both refuse with 403. GET is gated too — the document it
        # returns carries the provider base_urls and every path the safety
        # layers derive their allow and deny areas from.
        app.state.config_panel_enabled = state.config_panel_enabled
        # The refusal names the file when an unreadable config closed the panel.
        app.state.config_unreadable_path = state.config_unreadable_path

        # The panel reads the registry the rest of its process reads: a
        # deployment's registry carries the logbook adapter and the ARIEL
        # modules that deployment registered, and a registry built without them
        # is a different deployment. It is built from the config the panel
        # actually read, so the two cannot disagree about which deployment this
        # is. A config that names no application registry resolves to the
        # framework registry, which is what a panel outside a deployment gets.
        # A failure here is not fatal: the panel starts whatever its
        # configuration turns out to be.
        registry_ready = False
        if state.path is None:
            logger.info("Skipping registry initialization: no usable configuration")
        else:
            try:
                from osprey.registry import get_registry

                registry = get_registry(config_path=str(state.path))
                registry.initialize(silent=True)
                registry_ready = True
                logger.info("Registry initialized for ARIEL")
            except Exception as e:
                logger.warning(f"Registry initialization failed (non-fatal): {e}")

        # Try to connect to the database; degrade gracefully if unavailable.
        # This runs whenever a config object exists, INDEPENDENT of
        # config_errors: a vocabulary error degrades only the search path,
        # while browse, entries, status and publishing keep working.
        service = None
        if ariel_config is None:
            logger.info("Skipping database connection: no usable configuration")
        else:
            from osprey.services.ariel_search.exceptions import StoreSilentError

            try:
                from osprey.services.ariel_search import create_ariel_service
                from osprey.services.ariel_search.exceptions import ConfigurationError

                service = await create_ariel_service(
                    ariel_config, store_deadline_s=_STORE_DEADLINE_S
                )

                healthy, message = await service.health_check()
                if healthy:
                    logger.info(f"ARIEL service ready: {message}")
                else:
                    logger.warning(f"ARIEL service degraded: {message}")

                # A configuration the host contradicts degrades the search
                # path only, as a vocabulary error does: browse, entries,
                # status and publishing keep the service.
                try:
                    await service.verify_search_model_table()
                except ConfigurationError as table_error:
                    config_errors.append(table_error.message)
                    if config_status != CONFIG_STATUS_INVALID:
                        config_remedy = table_error.remedy or REMEDY_NAMED_KEY
                    config_status = CONFIG_STATUS_INVALID
            except StoreSilentError as e:
                logger.error(str(e))
                raise
            except Exception as e:
                logger.warning(
                    "\n"
                    "============================================================\n"
                    "  ARIEL: DATABASE NOT AVAILABLE — DEGRADED MODE\n"
                    "============================================================\n"
                    "  The database connection failed. ARIEL is running without\n"
                    "  search, browse, or entry persistence.\n"
                    "\n"
                    "  STILL WORKING: Web UI, drafts, config/settings endpoints\n"
                    "  NOT WORKING:   Search, browse, entry creation, status\n"
                    "\n"
                    "  To restore full functionality, start PostgreSQL and\n"
                    "  restart the server.\n"
                    f"\n  Error: {e}\n"
                    "============================================================"
                )

        # The providers this panel's searches and its entry inspector will ask
        # for are imported now, before the first request and after the store
        # deadline above has closed. A first lookup imports the provider's
        # adapter (seconds of CPU) on this event loop, where it would hold up
        # the timers of the requests running beside it. Without a service the
        # panel searches nothing, so nothing is resolved. Both read the
        # registry initialized above; when its initialization failed nothing
        # is resolved, since each lookup would initialize it again and log the
        # same failure, and the first request reports it as before. Nothing
        # here raises.
        if service is not None and registry_ready:
            from osprey.interfaces.ariel.api.routes import resolve_inspector_providers

            service.resolve_search_providers()
            resolve_inspector_providers(ariel_config)

        app.state.ariel_service = service
        app.state.config_errors = config_errors
        app.state.config_status = config_status
        app.state.config_remedy = config_remedy
        if config_errors:
            logger.warning(_config_banner(config_status, config_errors, config_remedy))

        yield

        # Cleanup
        logger.info("Shutting down ARIEL Web Interface...")
        if service is not None:
            await service.aclose()

    return lifespan


def create_app(config_path: str | Path | None = None) -> FastAPI:
    """Create the ARIEL Web Interface FastAPI application.

    App factory for ASGI servers and testing.

    Args:
        config_path: Optional path to config.yml file. If not provided,
            will search standard locations.

    Returns:
        Configured FastAPI application instance.
    """
    from osprey.interfaces.ariel.api.drafts import draft_router
    from osprey.interfaces.ariel.api.routes import router as api_router
    from osprey.interfaces.ariel.api.schemas import HealthFacts, HealthResponse
    from osprey.services.ariel_search.exceptions import DatabaseQueryError

    app = FastAPI(
        title="Logbook Search Interface",
        description="Agentic Retrieval Interface for Electronic Logbooks",
        version="1.0.0",
        lifespan=_create_lifespan(config_path),
    )

    app.include_router(api_router)
    app.include_router(draft_router)

    @app.get("/")
    async def root(request: Request) -> Response:
        """Serve main index.html."""
        return templates.TemplateResponse(request, "index.html")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Report liveness and the status facts that are safe without a credential."""
        config_status = getattr(app.state, "config_status", None)
        service = getattr(app.state, "ariel_service", None)
        if service is None:
            return HealthResponse(
                status="degraded",
                message=HEALTH_NO_SERVICE,
                config_status=config_status,
            )
        try:
            entry_count = await service.repository.count_entries()
            last_ingestion = await service.repository.get_last_ingestion()
        except DatabaseQueryError:
            return HealthResponse(
                status="degraded",
                message=HEALTH_STORE_NOT_ANSWERING,
                config_status=config_status,
            )
        return HealthResponse(
            status="healthy",
            message=HEALTH_OK,
            config_status=config_status,
            service=HealthFacts(
                entry_count=entry_count,
                last_ingestion=last_ingestion,
                enabled_search_modules=service.config.get_enabled_search_modules(),
                enabled_enhancement_modules=service.config.get_enabled_enhancement_modules(),
            ),
        )

    configure_interface_app(app, static_dir=STATIC_DIR)

    return app
