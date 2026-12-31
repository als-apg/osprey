"""OSPREY Channel Finder — FastAPI Application.

A web interface for exploring, searching, and managing control system channels.
Initializes the appropriate channel finder MCP pipeline registry based on config
and serves the frontend with REST and WebSocket endpoints.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fastapi import FastAPI
from fastapi.responses import FileResponse

from osprey.interfaces._app_setup import configure_interface_app
from osprey.utils.facility import facility_identity
from osprey_connectors.workspace import agent_data_base_dir
from osprey_facility import FACILITY_FILE
from osprey_facility.reading import load_facility

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from typing import Any

    from osprey.channel_roster import RosterResult
    from osprey.mcp_server.channel_finder_hierarchical.server_context import (
        ChannelFinderHierContext,
    )
    from osprey.mcp_server.channel_finder_in_context.server_context import (
        ChannelFinderICContext,
    )
    from osprey.mcp_server.channel_finder_middle_layer.server_context import (
        ChannelFinderMLContext,
    )
    from osprey.services.channel_directory.resolve import ResolvedSection
    from osprey.services.channel_finder.core.base_database import BaseDatabase
    from osprey.services.channel_finder.graph_index.reader import (
        GraphIndex,
        GraphIndexAbsence,
    )

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

#: The panel id of the application the machine state view belongs to.
MACHINE_STATE_PANEL_ID = "machine-state"


def feedback_dir(config: Mapping[str, Any] | None) -> str:
    """Repo-relative home of both feedback stores under the configured agent-data root.

    Used when the config names no ``store_path``. Both stores are written while
    the agent runs, so they belong in the durable STATE zone: ``data/`` is
    build-owned and checksummed into the manifest, and ``build/`` is wiped and
    re-rendered by every build. The capture hook resolves the same
    ``agent_data.base_dir`` key, so the pending-review file it writes is the one
    this app reads.

    Args:
        config: Loaded ``config.yml`` mapping, or ``None``.

    Returns:
        The feedback directory, relative to the repo unless ``base_dir`` is absolute.
    """
    return f"{agent_data_base_dir(config)}/feedback"


class _PipelineRegistry(Protocol):
    """What the app reads from a file-backed paradigm's registry."""

    @property
    def database(self) -> BaseDatabase: ...

    @property
    def facility_name(self) -> str: ...


def _init_hierarchical_registry() -> ChannelFinderHierContext:
    """Build the hierarchical channel-finder registry."""
    from osprey.mcp_server.channel_finder_hierarchical.server_context import (
        initialize_cf_hier_context,
    )

    return initialize_cf_hier_context()


def _init_middle_layer_registry() -> ChannelFinderMLContext:
    """Build the middle-layer channel-finder registry."""
    from osprey.mcp_server.channel_finder_middle_layer.server_context import (
        initialize_cf_ml_context,
    )

    return initialize_cf_ml_context()


def _init_in_context_registry() -> ChannelFinderICContext:
    """Build the in-context channel-finder registry."""
    from osprey.mcp_server.channel_finder_in_context.server_context import (
        initialize_cf_ic_context,
    )

    return initialize_cf_ic_context()


def _make_graph_context():
    """Build the graph-store context this app reads the graph paradigm through.

    The import is local because it pulls in the graph stack, which a deployment
    serving a file-backed paradigm has no use for. ``initialize()`` only resolves
    config — it dials nothing — so a store that is down costs startup nothing and
    surfaces as a failed read later, where the route can say so.

    Returns:
        An initialized graph-store context.

    Raises:
        GraphStoreError: The store's settings could not be resolved.
    """
    from osprey.mcp_server.graph.server_context import GraphContext

    context = GraphContext()
    context.initialize()
    return context


def _graph_ttl_filename(config) -> str | None:
    """Name the corpus the graph store was seeded from, for the UI to show.

    Only the file name travels: the configured path is relative to the config
    file's directory, so the rest of it names a location on the deployment host
    that means nothing to a browser.

    Args:
        config: The loaded project config.

    Returns:
        The corpus file name, or ``None`` when no ``services.graphdb`` block
        names one — including when the block is malformed, which is the graph
        store's problem to report and not a reason to refuse to serve.
    """
    from osprey.deployment.graphdb_service import resolve_graphdb_service_config

    try:
        graphdb_config = resolve_graphdb_service_config(config)
    except ValueError as exc:
        logger.warning("Could not read the services.graphdb block (%s)", exc)
        return None
    if graphdb_config is None or not graphdb_config.ttl_path:
        return None
    return Path(graphdb_config.ttl_path).name


def _open_graph_index(config) -> GraphIndex | GraphIndexAbsence:
    """Open the search index this deployment reads the graph paradigm through.

    The index is a file the build derives from the same corpus the store is
    seeded from, so it is opened once here rather than per request: the open
    costs a driver import and a ``meta`` read, and the connection it returns
    hands every query its own cursor.

    Fail-soft, exactly as the store context and the roster are. An index that
    is not there, cannot be read, or was written by another schema version is
    not a reason to refuse to start — it is a state the routes answer 503 from,
    and everything the app serves that is not the search index keeps working.
    So the absence itself is what lands on ``app.state.graph_index``, carrying
    the sentence the routes show.

    The imports are local because they pull DuckDB's driver in behind them, and
    a deployment serving a file-backed paradigm never opens an index at all.

    Args:
        config: The loaded project config.

    Returns:
        The open index, or the absence saying why there is none.
    """
    from osprey.deployment.graphdb_service import (
        GRAPHDB_REBUILD_HINT,
        resolve_graph_index_path,
    )
    from osprey.services.channel_finder.graph_index.reader import (
        GraphIndexAbsence,
        open_graph_index,
    )

    # No ``config_dir``: the render is found through ``OSPREY_CONFIG``, which is
    # what a deployed process gets and how the corpus beside it is resolved too.
    path = resolve_graph_index_path(config)

    opened = open_graph_index(path)
    if isinstance(opened, GraphIndexAbsence):
        # An index that has not been built yet is an ordinary state of a
        # serving app, so INFO, as for the roster's absence: the routes that
        # need one say so on the request that needs it. A file the driver
        # refused, or one written by another schema version, is not ordinary,
        # and an operator grepping WARNING for why search answers 503 must
        # find it.
        log = logger.info if opened.reason == "missing" else logger.warning
        log(
            "%s Build it with `%s`. Search, the ontology and the statistics report this.",
            opened.detail,
            GRAPHDB_REBUILD_HINT,
        )
    else:
        logger.info(
            "Search index opened at %s: %d channel bindings over %d devices",
            opened.path,
            opened.meta.binding_count,
            opened.meta.device_count,
        )
    return opened


def _read_channel_roster(config) -> RosterResult | None:
    """Enumerate the facility's channels once, for the routes that answer them.

    The roster is the facility file the build writes at the root of the render,
    read once here at startup rather than once per request. The store is never
    dialed for it: a render that holds the file answers even while the store is
    down, and a store that is up answers nothing this app can enumerate.

    Fail-soft. A deployment pointed at a graph store somebody else runs may hold
    no facility file, and that is a serving app whose two enumeration routes say
    why they cannot answer — not a reason to refuse to start.

    Args:
        config: The loaded project config.

    Returns:
        The roster — records, or the absence saying why there are none — or
        ``None`` when the read itself failed in a way the roster does not model.
    """
    try:
        from osprey.channel_roster import registered_channels

        roster = registered_channels(config)
    except Exception:
        logger.warning(
            "The channel roster could not be read; channel membership and enumeration "
            "will be answered as unavailable",
            exc_info=True,
        )
        return None

    if roster.absence is not None:
        logger.info(
            "No channel roster: %s The channel finder serves; its membership and "
            "enumeration routes report this.",
            roster.absence.message(),
        )
    elif roster.source is not None:
        logger.info(
            "Channel roster read: %d channels from %s",
            len(roster.records),
            roster.source.describe(),
        )
    return roster


def _roster_addresses(roster: RosterResult | None) -> tuple[str, ...]:
    """Return the roster's addresses once, deduplicated in the roster's order.

    A source may bind the same address twice — two graph bindings onto one
    channel, one database listing it under two devices — and a duplicate would
    make an enumeration's total disagree with what membership can find.

    Args:
        roster: The roster the app read, or ``None`` when it read none.

    Returns:
        Each address once, in the order the roster enumerated it.
    """
    if roster is None:
        return ()
    return tuple(dict.fromkeys(roster.addresses))


#: How the web app brings up each channel-finder paradigm it can serve, in the
#: order the UI offers them. A paradigm is attempted only when the config has a
#: ``channel_finder.pipelines.<paradigm>`` block for it, so the absence of a
#: block is a quiet skip while a block that fails to come up is a loud warning.
#: Serving a new file-backed paradigm is one entry here plus its config block.
#:
#: The graph paradigm is deliberately absent: it opens no database file, so
#: there is no registry to build and nothing here to name. The lifespan serves
#: it from the resolved mode instead.
_PIPELINE_REGISTRY_INITIALIZERS: tuple[tuple[str, Callable[[], _PipelineRegistry]], ...] = (
    ("hierarchical", _init_hierarchical_registry),
    ("middle_layer", _init_middle_layer_registry),
    ("in_context", _init_in_context_registry),
)


def _resolve_channel_directory(config: Mapping[str, Any]) -> ResolvedSection | None:
    """The checked ``channel_directory`` section, or ``None`` when it is absent or malformed.

    No ``project_dir``: a project-relative ``replay_file`` that is not on disk is
    not malformed config. The replay backend answers it unavailable with its
    reason, and the directory keeps serving.

    A malformed section is logged and served as no section: the panel then serves
    exactly what it serves without one.
    """
    from osprey.services.channel_directory.resolve import SectionError, resolve_section

    try:
        resolved = resolve_section(config)
    except SectionError as exc:
        logger.warning(
            "The channel_directory section is malformed (%s); the All PVs scope is not served", exc
        )
        return None
    if resolved is not None:
        for warning in resolved.warnings:
            logger.warning("%s", warning)
    return resolved


def _serves_machine_states(config: Mapping[str, Any]) -> bool:
    """Whether this login has the machine-state application and a real machine to use it on."""
    from osprey.deployment.web_terminals.roster import config_declares_panel
    from osprey_connectors.types import TARGET_LIVE, target_configured

    has_application = config_declares_panel(config, MACHINE_STATE_PANEL_ID)
    return has_application and target_configured(config.get("control_system"), TARGET_LIVE)


def _create_lifespan(
    config: dict[str, Any],
    channel_directory: ResolvedSection | None,
    project_cwd: str | None = None,
):
    """Create a lifespan context manager that initializes the pipeline registry.

    Args:
        config: The config ``create_app`` loaded.
        channel_directory: The checked ``channel_directory`` section, ``None`` when unconfigured.
        project_cwd: Project directory path for agent session use.

    The lifespan refuses to start the app when the render's facility file cannot
    be read or carries a header this reader does not read: the
    ``FacilityFileError`` of :func:`osprey.utils.facility.facility_identity`
    propagates, its message naming the rebuild.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        import httpx

        from osprey.services.channel_finder.utils.detection import detect_pipeline_config
        from osprey_connectors.config import default_config_path
        from osprey_connectors.workspace import resolve_config_path

        cf_config = config.get("channel_finder", {})

        # One resolver for the active paradigm, shared with the rest of the
        # framework: no local default that could disagree with it. Naming no
        # paradigm is legal but worth saying out loud, because what gets served
        # then depends on which pipeline happens to have a database configured.
        if "pipeline_mode" not in cf_config:
            logger.warning(
                "No 'channel_finder.pipeline_mode' configured; the active pipeline will be "
                "detected from the configured pipeline databases",
            )
        pipeline_type, _db_config = detect_pipeline_config(config)
        app.state.pipeline_type = pipeline_type
        app.state.project_cwd = project_cwd or str(Path.cwd())
        # The render is where the loaded config sits; a process that loaded
        # none still names the file it would have read.
        loaded_config = default_config_path()
        render_root = (
            Path(loaded_config).parent
            if loaded_config is not None
            else resolve_config_path().parent
        )
        identity = facility_identity(render_root, config.get("project_name"))
        app.state.facility_name = identity["name"] if identity is not None else ""

        # Whether the panel has the machine state view: the application, a real
        # machine and a list in the facility file. The file can be very large,
        # so it is read last, once, and only the yes or no is kept.
        app.state.machine_state = False
        if _serves_machine_states(config):
            try:
                app.state.machine_state = bool(
                    load_facility(render_root / FACILITY_FILE).get("machine_state")
                )
            except FileNotFoundError:
                logger.info("No machine state view: this render has no facility file")

        # Initialize all available pipeline registries so the UI can switch
        available: list[str] = []
        databases: dict[str, BaseDatabase] = {}
        facility_names: dict[str, str] = {}

        # The graph paradigm is store-backed rather than file-backed: its
        # channels live in a graph database reached over the network, so there
        # is no database file to open and no ``channel_finder.pipelines.graph``
        # block to read. It is served from the resolved mode alone, and the
        # empty ``databases`` map is the honest answer the routes report back —
        # the store is queried with the graph tools, not from this process.
        graph_backed = pipeline_type == "graph"
        app.state.graph_backed = graph_backed

        if graph_backed:
            available = ["graph"]
            logger.info(
                "Serving the graph paradigm: channels come from the graph store, which is "
                "queried with the read_cypher and get_schema tools, so no channel database "
                "is opened here",
            )

            # The store is the paradigm's only source, so the app holds one
            # context for it rather than resolving the connection per request.
            # A context that cannot be built leaves no attribute behind: the
            # routes answer 503 from its absence, and everything the app serves
            # that is not the graph keeps working.
            from osprey.mcp_server.graph.server_context import GraphStoreError

            try:
                app.state.graph_context = _make_graph_context()
            except GraphStoreError:
                logger.warning(
                    "The graph store context could not be built; graph queries will be "
                    "answered as unavailable",
                    exc_info=True,
                )
            app.state.graph_ttl_filename = _graph_ttl_filename(config)

            # The search index, opened beside the store context and held for
            # the same reason: one open per process rather than one per click.
            # What lands here is either the index or the absence explaining it,
            # so a route never has to ask a second question to answer 503.
            app.state.graph_index = _open_graph_index(config)

            # The paradigm's channels come from the staged corpus, read once
            # here. A file-backed paradigm gets no roster: its database is its
            # own enumeration, and reading a second one for it is the
            # divergence the roster exists to end.
            app.state.channel_roster = _read_channel_roster(config)

            # What the two routes actually serve, derived once: membership is
            # a set lookup and enumeration is an ordered list, and rebuilding
            # either per request would pay for the whole corpus on every call.
            app.state.channel_addresses = _roster_addresses(app.state.channel_roster)
            app.state.channel_address_index = frozenset(app.state.channel_addresses)
        else:
            # ``pipelines`` is a key every rendered config carries, and a graph
            # render leaves it empty — so read it as "whichever blocks are
            # there", never as "a mapping is guaranteed".
            pipelines_config = cf_config.get("pipelines") or {}
            for mode, initialize_registry in _PIPELINE_REGISTRY_INITIALIZERS:
                if mode not in pipelines_config:
                    logger.debug(
                        "No 'channel_finder.pipelines.%s' block configured; not serving %s",
                        mode,
                        mode,
                    )
                    continue
                try:
                    registry = initialize_registry()
                except Exception:
                    logger.warning(
                        "Configured '%s' pipeline failed to initialize; it will not be offered",
                        mode,
                        exc_info=True,
                    )
                    continue
                databases[mode] = registry.database
                facility_names[mode] = registry.facility_name
                available.append(mode)
                logger.info("Initialized %s pipeline registry", mode)

        app.state.available_pipelines = available
        app.state.databases = databases
        app.state.facility_names = facility_names

        # Initialize feedback store if hierarchical pipeline has feedback enabled
        app.state.feedback_store = None
        if "hierarchical" in available:
            feedback_config = (
                (config.get("channel_finder", {}).get("pipelines") or {})
                .get("hierarchical", {})
                .get("feedback", {})
            )
            if feedback_config.get("enabled", False):
                from osprey.mcp_server.channel_finder_common import resolve_cf_state_path
                from osprey.services.channel_finder.feedback.store import FeedbackStore

                store_path = feedback_config.get(
                    "store_path", f"{feedback_dir(config)}/hierarchical_feedback.json"
                )
                # Anchored on the deployment REPO root, not on this process's
                # working directory. `project_cwd` defaults to `Path.cwd()`,
                # which is wherever the operator happened to be standing — so
                # the same deployment wrote its feedback to a different place
                # depending on where the command was typed, and under `build/`
                # it wrote into the zone the next build deletes.
                resolved = Path(resolve_cf_state_path(str(store_path)))
                app.state.feedback_store = FeedbackStore(str(resolved))
                logger.info("Initialized feedback store at %s", resolved)

        # Initialize pending review store (unconditional — captures come from hook)
        app.state.pending_review_store = None
        try:
            from osprey.mcp_server.channel_finder_common import resolve_cf_state_path
            from osprey.services.channel_finder.feedback.pending_store import (
                PendingReviewStore,
            )

            # Same anchor as the feedback store above, for the same reason.
            pr_path = Path(resolve_cf_state_path(f"{feedback_dir(config)}/pending_reviews.json"))
            app.state.pending_review_store = PendingReviewStore(str(pr_path))
            logger.info("Initialized pending review store at %s", pr_path)
        except Exception:
            logger.debug("Could not initialize pending review store", exc_info=True)

        # Fall back if the resolved pipeline didn't initialize. Graph is
        # outside this rule in both directions: it brings up no registry that
        # could fail, and it is never the substitute for a paradigm that did.
        if not graph_backed and pipeline_type not in available and available:
            logger.warning(
                "Pipeline %r is not among the pipelines that came up (%s); serving %s instead",
                pipeline_type,
                available,
                available[0],
            )
            pipeline_type = available[0]
            app.state.pipeline_type = pipeline_type

        app.state.http_client = httpx.AsyncClient(timeout=30.0)

        # The channel directory, only when its section is configured: the service
        # follows the session's control target and builds its backends on
        # first use. The one thing started here is the alarm feed, in a task
        # of its own so a slow broker never delays the app: it reads its
        # history while nothing is asking, and the first alarms request finds
        # it loaded instead of starting it.
        if channel_directory is not None:
            from osprey.services.channel_directory.service import DirectoryService

            app.state.config = config
            app.state.channel_directory = channel_directory
            app.state.directory_service = DirectoryService(
                config, project_dir=resolve_config_path().parent
            )
            app.state.directory_warm = asyncio.create_task(
                app.state.directory_service.warm(), name="alarm-feed-start"
            )

            # Current values are read by a supervised child, never here.
            from osprey.interfaces.channel_finder import directory_values_supervisor

            supervisor = directory_values_supervisor.ValueSupervisor(resolve_config_path())
            await asyncio.to_thread(supervisor.start)
            app.state.directory_values = supervisor

        logger.info(
            "Channel Finder started (pipeline=%s, cwd=%s)",
            pipeline_type,
            app.state.project_cwd,
        )

        yield

        graph_context = getattr(app.state, "graph_context", None)
        if graph_context is not None:
            graph_context.shutdown()
        # An absence has no connection to close, so the handle is asked for one
        # rather than type-checked — which also lets a test install its own.
        # ``GraphIndex.close`` is idempotent, so closing twice is not an error.
        close_index = getattr(getattr(app.state, "graph_index", None), "close", None)
        if close_index is not None:
            close_index()
        await app.state.http_client.aclose()
        directory_values = getattr(app.state, "directory_values", None)
        if directory_values is not None:
            await asyncio.to_thread(directory_values.stop)
        directory_warm = getattr(app.state, "directory_warm", None)
        if directory_warm is not None:
            directory_warm.cancel()
            await asyncio.gather(directory_warm, return_exceptions=True)
        directory_service = getattr(app.state, "directory_service", None)
        if directory_service is not None:
            await directory_service.aclose()

    return lifespan


def create_app(project_cwd: str | None = None) -> FastAPI:
    """Create the Channel Finder FastAPI application.

    Args:
        project_cwd: Project directory for agent session use.
            Falls back to current working directory.

    Returns:
        Configured FastAPI application.
    """
    from osprey.interfaces.channel_finder import (
        database_api,
        feedback_api,
        pending_review_api,
    )
    from osprey_connectors.workspace import load_osprey_config

    config = load_osprey_config()
    channel_directory = _resolve_channel_directory(config)

    app = FastAPI(
        title="OSPREY Channel Finder",
        description="Web interface for exploring and managing control system channels",
        version="1.0.0",
        lifespan=_create_lifespan(config, channel_directory, project_cwd),
    )

    @app.get("/health")
    async def health():
        pipeline_type = getattr(app.state, "pipeline_type", "unknown")
        return {
            "status": "healthy",
            "service": "channel-finder",
            "pipeline_type": pipeline_type,
        }

    @app.get("/")
    async def root():
        return FileResponse(STATIC_DIR / "index.html")

    # Database REST API
    app.include_router(database_api.router, prefix="/api")

    # Feedback management API
    app.include_router(feedback_api.router, prefix="/api")

    # Pending review API
    app.include_router(pending_review_api.router, prefix="/api")

    # channel directory API, only when the section is configured
    if channel_directory is not None:
        from osprey.interfaces.channel_finder import directory_api

        app.include_router(directory_api.router, prefix="/api/directory")

    configure_interface_app(app, static_dir=STATIC_DIR)

    return app
