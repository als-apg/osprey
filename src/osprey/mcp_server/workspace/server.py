"""OSPREY Workspace MCP Server.

FastMCP server exposing artifact, visualization, and screen capture tools.

Usage:
    python -m osprey.mcp_server.workspace
"""

import logging
import os
from collections.abc import Mapping

from fastmcp import FastMCP

logger = logging.getLogger("osprey.mcp_server.workspace")

mcp = FastMCP(
    "osprey_workspace",
    instructions="Manage artifacts, capture screens, and run data visualizations",
)


def create_server() -> FastMCP:
    """Initialize workspace singletons and import tool modules, then return the server."""
    from osprey.mcp_server.startup import (
        initialize_workspace_singletons,
        prime_config_builder,
        startup_timer,
    )
    from osprey_connectors.workspace import resolve_agent_data_root

    # Prime the main ConfigBuilder and registry so downstream services
    # (LimitsValidator, pattern_detection) find their config when tools
    # like create_static_plot call execute_code().
    prime_config_builder()

    # Session working root used by other tools at call time; the artifact
    # store itself is rooted at the shared data root inside
    # initialize_workspace_singletons().
    logger.info("Workspace root: %s", resolve_agent_data_root())
    initialize_workspace_singletons()

    # Import tool modules (each registers itself via @mcp.tool())
    with startup_timer("tool_imports"):
        from osprey.mcp_server.workspace.tools import (  # noqa: F401
            archiver_downsample,
            artifact_export,
            artifact_query,
            artifact_register,
            create_dashboard,
            create_document,
            create_interactive_plot,
            create_static_plot,
            facility_description,
            focus_tools,
            panel_tools,
            provenance_locator,
            screen_capture,
            session_log,
            setup,
            submit_response,
        )

    register_optional_tools(mcp, os.environ)

    logger.info("Workspace MCP server initialised with all tools registered")
    return mcp


def register_optional_tools(server: FastMCP, environ: Mapping[str, str]) -> None:
    """Register the tools this process's runtime brings, on ``server``.

    ``draft_setting_change`` exists only where this login has a tray: a terminal
    login and a request store on disk. A host run and a dispatch worker have
    neither, so the tool is absent there even when the render allows it.
    ``prior_answer_read`` exists only in a dispatched run whose history replayed
    a shortened answer: everywhere else no run is readable, so the tool could
    only refuse.

    Args:
        server: The server to register on.
        environ: The process environment the runtime facts are read from.
    """
    from osprey.settings_changes.store import tray_available

    if tray_available(environ, environ.get("OSPREY_TERMINAL_USER")):
        from osprey.mcp_server.workspace.tools import settings_draft

        settings_draft.register(server)

    from osprey.mcp_server.dispatch_worker.prior_answers import (
        PRIOR_ANSWER_RUNS_ENV,
        parse_run_ids,
    )

    if parse_run_ids(environ.get(PRIOR_ANSWER_RUNS_ENV)):
        from osprey.mcp_server.workspace.tools import prior_answer

        prior_answer.register(server)
