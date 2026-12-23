"""MCP tool: bring up a live Phoebus Data Browser for a PV list + time range.

``.plt`` generation is a first-class action of the Phoebus agent. Two design
choices shape this tool:

* No embedded LLM styling call. The calling agent is already an LLM — it
  supplies styling as structured tool arguments (``styling=``) rather than a
  natural-language ``query`` that a second model would have to interpret.
* Live-open instead of a ``myapp://`` hand-off. This tool writes a styled
  ``.plt`` into the workspace (reusing ``plt_generator``) and POSTs its
  *content* to the agent bridge's ``POST /open`` — the same bridge-client
  path ``phoebus_open_panel`` uses (``bridge_tools._http_post_open``) — so
  the Data Browser opens directly in the shared control-room Phoebus.

Content over path (Gap-1): this tool runs in a web-terminal container that
does not share a writable filesystem with the bridge's container, so the
``.plt`` *path* written here is meaningless to the bridge. Instead, the
generated XML is read back and POSTed as ``{"content": <xml>, "extension":
"plt"}`` — the bridge writes its own temp file and opens that. The local
``.plt`` written by ``plt_generator`` is kept only as a shareable artifact
(``plt_file`` in the result, a path in *this* tool's own container) for the
operator to inspect or download; the open does not depend on it.

Facility-neutral archiver binding: the archiver-appliance URL bound into the
generated ``.plt`` is never hardcoded here — it is resolved from
``PHOEBUS_ARCHIVER_URL`` (env) or ``phoebus.archiver_url`` (config.yml), and
omitted entirely (live-only PVs, no historical backfill) when neither is set.
"""

from __future__ import annotations

import json
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar, cast

import anyio
from pydantic import ValidationError

from osprey.mcp_server.control_system.target_banner import (
    PHOEBUS_SUBJECT,
    baseline_pinned_line,
    prepend_line,
    refuse_off_the_default,
)
from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import panel_op
from osprey.mcp_server.phoebus import plt_generator
from osprey.mcp_server.phoebus.models import (
    AnnotationConfig,
    LineStyle,
    PlotConfig,
    PointType,
    PVConfig,
    TimeRange,
    TraceType,
)
from osprey.mcp_server.phoebus.server import mcp
from osprey.mcp_server.phoebus.tools.bridge_tools import (
    _UNREACHABLE_HINTS,
    _bridge_error_message,
    _http_post_open,
)
from osprey_connectors.workspace import (
    agent_data_base_dir,
    anchored_path,
    load_osprey_config,
    resolve_project_root,
)

logger = logging.getLogger("osprey.mcp_server.tools.phoebus_databrowser")

_EnumT = TypeVar("_EnumT", bound=Enum)

# Default color palette for multiple PVs, rotated trace by trace.
_DEFAULT_COLORS: list[tuple[int, int, int]] = [
    (0, 100, 200),  # Blue
    (200, 0, 0),  # Red
    (0, 150, 0),  # Green
    (200, 100, 0),  # Orange
    (150, 0, 150),  # Purple
    (0, 150, 150),  # Teal
    (150, 150, 0),  # Olive
    (100, 100, 100),  # Gray
]

_MAX_TITLE_CHANNELS = 5  # channels named in the auto-generated title before "+N more"


def _archiver_url() -> str | None:
    """Resolve the archiver-appliance URL bound into generated ``.plt`` files.

    Facility-neutral: no default archiver is baked in here (see module
    docstring). Resolution order:

    1. ``PHOEBUS_ARCHIVER_URL`` env var — wins outright when set.
    2. ``phoebus.archiver_url`` in config.yml.
    3. ``None`` — PVs are emitted without an ``<archive>`` binding.
    """
    env = os.environ.get("PHOEBUS_ARCHIVER_URL", "").strip()
    if env:
        return env
    config = load_osprey_config()
    value = config.get("phoebus", {}).get("archiver_url")
    return str(value) if value else None


def _plot_dir() -> Path:
    """Resolve the directory generated ``.plt`` files are written to.

    Runtime output, so it belongs under the deployment's agent-data root — read
    from ``agent_data.base_dir`` rather than spelled here — and a configured
    ``phoebus.plot_dir`` is anchored on the repo root the same way every other
    configured path is. Both halves matter: neither the default nor the
    configured value may resolve against the working directory, which for an
    MCP server is whatever launched it.
    """
    config = load_osprey_config()
    configured = (config.get("phoebus", {}) or {}).get("plot_dir")
    relative = str(configured or f"{agent_data_base_dir(config)}/plots")
    out = anchored_path(relative, resolve_project_root(config))
    out.mkdir(parents=True, exist_ok=True)
    return out


def _default_title(channels: list[str]) -> str:
    if len(channels) <= _MAX_TITLE_CHANNELS:
        names = ", ".join(channels)
    else:
        shown = ", ".join(channels[:_MAX_TITLE_CHANNELS])
        names = f"{shown} +{len(channels) - _MAX_TITLE_CHANNELS} more"
    return f"Data Browser: {names}"


def _coerce_color(value: object, field: str) -> tuple[int, int, int]:
    """Validate a styling color value: a 3-element ``[r, g, b]`` sequence of
    ints in 0-255. Raises ``ValueError`` naming *field* on any mismatch."""
    try:
        r, g, b = cast("tuple[Any, Any, Any]", value)
    except (TypeError, ValueError):
        raise ValueError(
            f"'{field}' must be a 3-element [r, g, b] sequence, got {value!r}."
        ) from None
    for component, axis_name in ((r, "r"), (g, "g"), (b, "b")):
        if (
            isinstance(component, bool)
            or not isinstance(component, int)
            or not (0 <= component <= 255)
        ):
            raise ValueError(f"'{field}.{axis_name}' must be an int in 0-255, got {component!r}.")
    return (r, g, b)


def _coerce_enum(enum_cls: type[_EnumT], value: object, field: str) -> _EnumT:
    """Coerce *value* to *enum_cls*, raising ``ValueError`` naming *field*
    (with the valid choices) instead of the enum's bare ``ValueError``."""
    try:
        return enum_cls(value)
    except ValueError:
        valid = ", ".join(m.value for m in enum_cls)
        raise ValueError(f"'{field}' must be one of {valid}, got {value!r}.") from None


def _build_plot_config(
    channels: list[str],
    title: str | None,
    start_time: str,
    end_time: str,
    styling: dict | None,
) -> PlotConfig:
    """Translate tool arguments into a ``PlotConfig``, applying this module's
    defaults (color rotation, appearance) wherever ``styling`` leaves a value
    unspecified.

    Raises ``ValueError`` (naming the offending ``styling`` field) on any
    malformed sub-field — enum coercion, color tuples, or
    ``AnnotationConfig`` construction — so the caller can turn it into a
    clean ``validation_error`` envelope instead of a raw pydantic/enum
    exception.
    """
    styling = styling or {}
    per_pv: dict = styling.get("pvs", {})

    pvs: list[PVConfig] = []
    for i, name in enumerate(channels):
        pv_style: dict = per_pv.get(name, {})
        field_prefix = f"pvs.{name}"
        color = pv_style.get("color")
        color = (
            _DEFAULT_COLORS[i % len(_DEFAULT_COLORS)]
            if color is None
            else _coerce_color(color, f"{field_prefix}.color")
        )
        try:
            pvs.append(
                PVConfig(
                    name=name,
                    display_name=pv_style.get("display_name", name),
                    color_red=color[0],
                    color_green=color[1],
                    color_blue=color[2],
                    trace_type=_coerce_enum(
                        TraceType,
                        pv_style.get("trace_type", TraceType.LINE.value),
                        f"{field_prefix}.trace_type",
                    ),
                    line_style=_coerce_enum(
                        LineStyle,
                        pv_style.get("line_style", LineStyle.SOLID.value),
                        f"{field_prefix}.line_style",
                    ),
                    line_width=pv_style.get("line_width", 2),
                    point_type=_coerce_enum(
                        PointType,
                        pv_style.get("point_type", PointType.NONE.value),
                        f"{field_prefix}.point_type",
                    ),
                    point_size=pv_style.get("point_size", 2),
                    axis=pv_style.get("axis", 0),
                )
            )
        except ValidationError as exc:
            raise ValueError(f"Invalid styling for '{field_prefix}': {exc}") from exc

    bg = _coerce_color(styling.get("background", (255, 255, 255)), "background")
    fg = _coerce_color(styling.get("foreground", (0, 0, 0)), "foreground")

    annotations: list[AnnotationConfig] = []
    for idx, annotation in enumerate(styling.get("annotations", [])):
        field = f"annotations[{idx}]"
        try:
            annotations.append(AnnotationConfig(**annotation))
        except (ValidationError, TypeError) as exc:
            raise ValueError(f"Invalid styling for '{field}': {exc}") from exc

    try:
        return PlotConfig(
            title=title or _default_title(channels),
            pvs=pvs,
            time_range=TimeRange(start=start_time, end=end_time),
            annotations=annotations,
            background_red=bg[0],
            background_green=bg[1],
            background_blue=bg[2],
            foreground_red=fg[0],
            foreground_green=fg[1],
            foreground_blue=fg[2],
            show_grid=styling.get("show_grid", True),
            show_legend=styling.get("show_legend", True),
            show_toolbar=styling.get("show_toolbar", True),
            scroll=styling.get("scroll", True),
            update_period=styling.get("update_period", 3.0),
            axis_name=styling.get("axis_name", "Values"),
            auto_scale=styling.get("auto_scale", True),
            axis_min=styling.get("axis_min"),
            axis_max=styling.get("axis_max"),
            log_scale=styling.get("log_scale", False),
        )
    except ValidationError as exc:
        raise ValueError(f"Invalid styling: {exc}") from exc


@mcp.tool()
async def phoebus_open_databrowser(
    channels: list[str],
    start_time: str = "-24 hours",
    end_time: str = "now",
    title: str | None = None,
    styling: dict | None = None,
) -> str:
    """Bring up a live Phoebus Data Browser for a PV list and time range.

    Generates a styled Data Browser ``.plt`` (archiver-bound when an archiver
    URL is configured) and opens it in the shared Phoebus via the agent
    bridge's ``POST /open``, returning a handle so the result can be
    perceived visually with ``phoebus_snapshot`` (a Data Browser is a JavaFX
    chart, not a widget tree — ``phoebus_perceive``/``phoebus_drive`` do not
    apply to it).

    Args:
        channels: List of PV/channel names to plot. Required, non-empty.
        start_time: Start of the time range (e.g. ``"-24 hours"``,
            ``"2024-01-01 00:00:00"``).
        end_time: End of the time range (e.g. ``"now"``).
        title: Plot title. Defaults to a title listing the channels.
        styling: Optional structured styling, supplied by the calling agent
            (no embedded LLM styling call is made here):
            ``{"pvs": {"<channel>": {"color": [r,g,b], "display_name": str,
            "trace_type": "LINE"|"AREA"|"STEP"|"BARS",
            "line_style": "SOLID"|"DASH"|"DOT"|"DASHDOT", "line_width": int,
            "point_type": "NONE"|"CIRCLE"|"SQUARE"|"DIAMOND"|"TRIANGLE",
            "point_size": int, "axis": int}, ...},
            "background": [r,g,b], "foreground": [r,g,b],
            "show_grid": bool, "show_legend": bool, "show_toolbar": bool,
            "scroll": bool, "update_period": float, "axis_name": str,
            "auto_scale": bool, "axis_min": float, "axis_max": float,
            "log_scale": bool, "annotations": [...]}``. Any key omitted uses
            this module's default.

    Returns:
        JSON ``{"status": "success", "handle": "handle:d-N", "plt_file":
        "<path>", "id": "d-N", "ready": <bool>, "channel_count": <int>,
        "focused": <bool>}``.
        ``plt_file`` is a local copy in *this tool's own container* — a
        shareable artifact for the operator, not the path the bridge opened
        (the bridge is sent the ``.plt`` content directly; see module
        docstring). ``focused`` reports whether the Web Terminal tab-focus
        notification (best-effort, mirrors ``phoebus_open_panel``) succeeded.
        While the session's control-system target differs from the deployment
        baseline, one informational line naming both targets precedes that JSON
        (see the ``bridge_tools`` module docstring).
    """
    # A login with no control target, or one that may not use the default
    # target, is shown no screens of the default target.
    refuse_off_the_default(subject=PHOEBUS_SUBJECT)
    if not channels:
        make_error(
            "validation_error",
            "No channels provided.",
            ["Pass at least one PV/channel name in 'channels'."],
        )

    try:
        plot_config = _build_plot_config(channels, title, start_time, end_time, styling)
    except ValueError as exc:
        make_error(
            "validation_error",
            f"Invalid 'styling': {exc}",
            [
                "Check styling field types/values against the documented schema "
                "(see the phoebus_open_databrowser docstring)."
            ],
        )

    plt_path = plt_generator.create_plt_from_config(
        plot_config,
        workspace_dir=_plot_dir(),
        archiver_url=_archiver_url(),
    )
    plt_content = Path(plt_path).read_text()

    try:
        status, body = await anyio.to_thread.run_sync(
            _http_post_open, {"content": plt_content, "extension": "plt"}
        )
    except Exception as exc:
        make_error(
            "phoebus_unreachable",
            f"Could not reach the Phoebus bridge: {exc}",
            _UNREACHABLE_HINTS,
        )

    if status != 200:
        make_error(
            "phoebus_open_failed",
            _bridge_error_message(body, status),
            [
                "Confirm the Phoebus bridge routes .plt resources to the Data "
                "Browser application (app-aware POST /open)."
            ],
        )

    display_id: str = body.get("id", "")
    if not display_id:
        make_error(
            "phoebus_open_failed",
            "Phoebus bridge returned a success response with no display id.",
            ["This may indicate a bridge version mismatch; check the bridge logs."],
        )

    # Best-effort UX signal, mirroring phoebus_open_panel: switch the Web
    # Terminal to this instance's panel tab so the operator sees the Data
    # Browser they just opened. A missing/unreachable web terminal (CLI-only
    # mode) must never turn a successful open into a failure.
    focused = False
    panel_id = os.environ.get("OSPREY_SERVER_NAME", "phoebus")
    try:
        opened = await anyio.to_thread.run_sync(panel_op, "open", {"member": panel_id})
        focused = bool(opened["ok"])
    except Exception as exc:
        logger.debug("panel open failed (non-fatal): %s", exc)

    return prepend_line(
        baseline_pinned_line(PHOEBUS_SUBJECT),
        json.dumps(
            {
                "status": "success",
                "handle": f"handle:{display_id}",
                "plt_file": plt_path,
                "id": display_id,
                # No readiness poll here (unlike phoebus_open_panel): a Data
                # Browser is a streaming chart, not a widget tree that
                # perceive/drive would race against JavaFX model loading — the
                # bridge's own "ready" is passed through as-is.
                "ready": bool(body.get("ready", False)),
                "channel_count": len(channels),
                "focused": focused,
            }
        ),
    )
