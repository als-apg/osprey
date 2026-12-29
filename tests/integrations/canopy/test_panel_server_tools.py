"""The CANOPY panel's declared hop permissions equal the tools CANOPY registers.

Needs CANOPY installed: the gate installs the pinned export. ``mcp_allow`` and
``mcp_ask`` are what the agent's settings render from; a tool CANOPY offers that
neither list names would reach the agent with no permission entry at all.
"""

from __future__ import annotations

from canopy_mcp import server as canopy_server

from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID, SIDECAR_PANELS


def _registered() -> set[str]:
    """Every tool CANOPY can offer: authoring on, and the workspace the sidecar opts into."""
    canopy_server.register_all()
    canopy_server.set_authoring(True)
    canopy_server.set_workspace_tools(True)
    return set(canopy_server.registered_tools())


def test_panel_server_tools_match_canopy() -> None:
    panel = SIDECAR_PANELS[CANOPY_PANEL_ID]
    allow, ask = set(panel.mcp_allow), set(panel.mcp_ask)
    assert not allow & ask
    assert _registered() == allow | ask
    assert ask == set(canopy_server.AUTHORING_TOOLS)
    assert len(canopy_server.AUTHORING_TOOLS) == 7
    assert len(panel.mcp_ask) == 7 and len(panel.mcp_allow) == 13


def test_the_read_tools_are_the_ones_left_with_authoring_off() -> None:
    panel = SIDECAR_PANELS[CANOPY_PANEL_ID]
    _registered()
    canopy_server.set_authoring(False)
    try:
        left = set(canopy_server.registered_tools())
    finally:
        canopy_server.set_authoring(True)
    assert left == set(panel.mcp_allow)


def test_the_workspace_tools_ride_the_allow_list() -> None:
    """Allowed without a prompt, and exactly the two the workspace opt-in offers."""
    panel = SIDECAR_PANELS[CANOPY_PANEL_ID]
    workspace = set(canopy_server.WORKSPACE_TOOLS)
    assert workspace == {"get_workspace", "set_workspace"}
    assert workspace <= set(panel.mcp_allow)
    assert not workspace & set(panel.mcp_ask)
    assert not workspace & set(canopy_server.AUTHORING_TOOLS)
    _registered()
    canopy_server.set_workspace_tools(False)
    try:
        left = set(canopy_server.registered_tools())
    finally:
        canopy_server.set_workspace_tools(True)
    assert left == set(panel.mcp_allow) - workspace | set(panel.mcp_ask)


def test_the_screen_record_is_a_read_tool() -> None:
    """``get_screen_record`` is allowed without a prompt, and stays with either switch off.

    It returns what a screen is and shows, rendered headless or captured from
    the operator's window; it writes no PV and edits no screen. CANOPY groups it
    with neither the authoring nor the workspace tools, so it is in the read set.
    """
    panel = SIDECAR_PANELS[CANOPY_PANEL_ID]
    tool = "get_screen_record"
    assert tool in panel.mcp_allow
    assert tool not in panel.mcp_ask and tool not in panel.mcp_session
    assert tool not in canopy_server.AUTHORING_TOOLS
    assert tool not in canopy_server.WORKSPACE_TOOLS
    _registered()
    canopy_server.set_authoring(False)
    canopy_server.set_workspace_tools(False)
    try:
        left = set(canopy_server.registered_tools())
    finally:
        canopy_server.set_authoring(True)
        canopy_server.set_workspace_tools(True)
    assert tool in left
