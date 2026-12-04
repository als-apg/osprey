"""OSPREY Workspace MCP Server.

FastMCP server exposing artifact, visualization, and screen capture tools.

Usage:
    python -m osprey.mcp_server.workspace
"""

import logging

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
            prior_answer,
            provenance_locator,
            screen_capture,
            session_log,
            setup,
            submit_response,
        )

    register_request_tool(mcp, _rendered_config())

    logger.info("Workspace MCP server initialised with all tools registered")
    return mcp


def _rendered_config() -> dict:
    """The rendered config this server runs under (empty when it cannot be read)."""
    from osprey_connectors.workspace import load_osprey_config

    return load_osprey_config()


def register_request_tool(server: FastMCP, config: dict | None) -> bool:
    """Register the agent's request filing tool where the render offers it.

    The predicate is the one the render's permission rows follow
    (:func:`osprey.registry.mcp.request_tool_offered`), so a render where
    Requests are off, or where no person can be behind the login, serves no
    such tool.

    Returns:
        Whether the tool was registered.
    """
    from osprey.registry.mcp import request_tool_offered

    if not request_tool_offered(config):
        return False
    from osprey.mcp_server.workspace.tools import request_file

    request_file.register(server)
    return True
