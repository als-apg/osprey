"""OSPREY Facility Knowledge MCP Server.

FastMCP server exposing OKF bundle read tools: list_concepts, read_concept,
search, and view_asset (an image the bundle stores).  The bundle root is resolved from the ``facility_knowledge.bundle_path``
key in config.yml (via ``OSPREY_CONFIG``), relative to the config file's parent
directory when the value is not absolute.

Usage::

    python -m osprey.mcp_server.facility_knowledge
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn
from urllib.parse import quote

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult

from osprey.mcp_server.errors import make_error
from osprey_connectors.safety_file import SHARED_FILE_MODE, atomic_replace, ensure_shared_dir

if TYPE_CHECKING:
    # Imported at type-checking time only so the runtime import stays lazy
    # (mirrors seeder/ttl_seeder.py — the bundle is constructed in create_server).
    from osprey.services.facility_knowledge.okf.bundle import OKFBundle

logger = logging.getLogger("osprey.mcp_server.facility_knowledge")

mcp = FastMCP(
    "osprey_facility_knowledge",
    instructions=(
        "Read and draft OKF facility knowledge documents: list concepts, read a concept "
        "by ID, search the bundle for a query string, or draft/update a concept document. "
        "Every concept comes with a url that opens it in the KNOWLEDGE panel; cite it as a "
        "markdown link. "
        "view_asset returns an image a concept embeds, by the path read_concept lists. "
        "draft_concept requires human approval via the PreToolUse hook before the write "
        "is committed to disk."
    ),
)

# ---------------------------------------------------------------------------
# Concept links
# ---------------------------------------------------------------------------

#: Where the KNOWLEDGE panel sits under the page the operator is on, with no
#: leading slash. Relative on purpose: the browser resolves it against that
#: page, so one spelling reaches the panel from a deployment served at ``/``
#: and from a per-user mount at ``/u/<user>/`` alike, and this server needs to
#: know neither. The web terminal reverse-proxies the panel at this path;
#: ``tests/registry/test_okf_panel_registration.py`` holds the two spellings
#: against each other.
KNOWLEDGE_PANEL_PATH = "panel/okf"


def concept_url(concept_id: str) -> str:
    """The link that opens *concept_id* in the KNOWLEDGE panel.

    The id travels in the fragment, which the panel reads at boot and
    percent-decodes, so it is encoded here with ``/`` left intact — the
    separator the panel's own in-page links already use, which leaves an
    ordinary id spelled exactly as it reads.

    The result carries no scheme, no host, no leading slash and no per-user
    mount prefix, and it never will: the page that supplies those is the
    browser's, and it is the half this server does not have.

    Args:
        concept_id: OKF §2 path-minus-extension identifier.

    Returns:
        ``panel/okf#<concept id, percent-encoded>``.
    """
    return f"{KNOWLEDGE_PANEL_PATH}#{quote(concept_id, safe='/')}"


# ---------------------------------------------------------------------------
# Bundle resolution
# ---------------------------------------------------------------------------

_bundle: OKFBundle | None = None  # resolved lazily at startup by create_server

#: Why :data:`_bundle` is ``None``, recorded by :func:`create_server` so the
#: tools can name the cause instead of guessing. ``None`` here means
#: ``create_server`` never ran — the genuine "server not initialised" case, and
#: the only one of the three the operator fixes by starting the server.
_bundle_error: tuple[str, str, list[str]] | None = None

# ---------------------------------------------------------------------------
# Concurrent-draft collision guard
# ---------------------------------------------------------------------------

# Defense-in-depth guard for concurrent draft attempts on the same concept ID.
# Because draft_concept contains no await points, the asyncio event loop never
# yields mid-call, so two "concurrent" callers are actually serialised by the
# event loop and this set will not fire under normal operation.  It is kept as
# a latent safeguard in case an await is introduced in the write path later.
_drafts_in_flight: set[str] = set()

# ---------------------------------------------------------------------------
# Freshness marker
# ---------------------------------------------------------------------------

#: Fixed-name freshness marker written at the bundle root after every draft.
#: A search sidecar watching the bundle remembers the last mtime it acted on and
#: re-indexes when that mtime advances, so a fresh draft becomes searchable
#: promptly instead of waiting out the sidecar's full fallback sweep.  The file
#: is only ever *replaced*, never deleted, so a consumer can never observe it
#: missing and skip an update.
TOUCH_MARKER_NAME = ".qmd-touch"


#: The qmd sidecar only stats it for its mtime; no other uid opens it.
_TOUCH_MARKER_MODE = 0o600


def _touch_bundle_marker(root: Path) -> bool:
    """Advance the bundle's :data:`TOUCH_MARKER_NAME` freshness marker.

    Atomically rewrites ``<root>/.qmd-touch`` with the current UTC timestamp,
    which advances the file's mtime.  The marker is never deleted or truncated
    in place, so a consumer polling its mtime cannot race a producer.

    Marker mtime resolution is the filesystem's, so two drafts landing inside
    the same mtime tick may present as one advance; the consumer's interval
    sweep is the backstop for that case.

    A failure here does not invalidate the draft that was just written — the
    document is on disk and the consumer's interval sweep will still find it —
    so the error is logged and reported rather than raised.

    Args:
        root: Bundle root directory to write the marker into.

    Returns:
        ``True`` if the marker was rewritten, ``False`` if the write failed.
    """
    marker = root / TOUCH_MARKER_NAME
    try:
        text = f"{datetime.now(UTC).isoformat()}\n"
        atomic_replace(marker, text.encode("utf-8"), mode=_TOUCH_MARKER_MODE, sync="required")
    except OSError as exc:
        logger.warning(
            "draft_concept: could not update freshness marker %s: %s — the search "
            "index will pick the draft up on its next interval sweep",
            marker,
            exc,
        )
        return False
    return True


def _get_bundle() -> OKFBundle:
    """Return the initialised OKFBundle singleton.

    Three different faults leave the bundle unavailable, and they have three
    different fixes: the deployment never named a bundle, the bundle it named
    could not be loaded, or the server was never started. Answering all three
    with "start the server" sent an operator whose config was wrong to restart a
    server that was already running. :func:`create_server` records which one it
    was; this raises that one.

    Raises:
        ToolError: Carrying ``bundle_not_configured``, ``bundle_load_failed`` or
            ``server_not_initialised``, whichever actually applies.
    """
    if _bundle is None:
        code, message, remedies = _bundle_error or (
            "server_not_initialised",
            "Facility knowledge bundle has not been initialised.",
            ["Start the server via `python -m osprey.mcp_server.facility_knowledge`."],
        )
        make_error(code, message, remedies)
    return _bundle


def _resolve_bundle_path(config: dict, config_dir: Path) -> Path | None:
    """Look up ``facility_knowledge.bundle_path`` in *config* and resolve it.

    Resolution itself is delegated to the shared
    :func:`osprey.services.facility_knowledge.bundle_path.resolve_bundle_path`
    so this server, the CLI and the OKF panel open the same directory.

    Every step of the lookup is a ``.get``, and an unusable value answers
    ``None`` rather than raising. A config with no ``facility_knowledge`` block
    is the ordinary shape for a deployment that runs this server without a
    bundle yet; so, less obviously, is a block present but empty
    (``facility_knowledge:`` with nothing under it) or one whose
    ``bundle_path`` was emptied but left in place. Every one of those spellings
    is the same missing configuration and answers ``None`` here, so
    :func:`create_server` warns once naming the config file and records
    ``bundle_not_configured``; every tool then refuses with that code, which
    names the key an operator has to set rather than telling them to start a
    server that is already running.

    Args:
        config: Parsed OSPREY config dict.
        config_dir: Directory of the config file; relative paths resolve
            against the project root derived from it.

    Returns:
        Absolute :class:`~pathlib.Path` to the bundle root, or ``None`` when
        ``facility_knowledge.bundle_path`` is absent, empty, or not a path.
    """
    from osprey.services.facility_knowledge.bundle_path import resolve_bundle_path

    section = config.get("facility_knowledge")
    raw = section.get("bundle_path") if isinstance(section, dict) else None
    if not isinstance(raw, str | Path) or not str(raw).strip():
        return None
    return resolve_bundle_path(raw, config_dir)


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------


def create_server() -> FastMCP:
    """Initialise the bundle singleton and register tools, then return the server.

    Reads ``facility_knowledge.bundle_path`` from the OSPREY config, constructs
    an :class:`~osprey.services.facility_knowledge.okf.bundle.OKFBundle`, and
    imports the tool modules so that ``@mcp.tool()`` decorators self-register.

    Returns:
        The configured :class:`~fastmcp.FastMCP` instance.
    """
    global _bundle, _bundle_error

    from osprey.services.facility_knowledge.okf.bundle import (
        OKFBundle,
        OKFBundleError,
        ranked_search_kwargs,
    )
    from osprey_connectors.workspace import load_osprey_config, resolve_config_path

    config_path = resolve_config_path()
    config = load_osprey_config()

    _bundle_error = None

    bundle_path = _resolve_bundle_path(config, config_path.parent)
    if bundle_path is None:
        logger.warning(
            "facility_knowledge.bundle_path is not set in %s — the facility-knowledge "
            "server starts, but every tool will refuse with 'bundle_not_configured' "
            "until the key names a bundle directory",
            config_path,
        )
        _bundle_error = (
            "bundle_not_configured",
            "This deployment names no facility knowledge bundle.",
            [
                "Set `facility_knowledge.bundle_path` in the deployment's config "
                "and run `osprey build`.",
            ],
        )

    if bundle_path is not None:
        try:
            _bundle = OKFBundle(bundle_path, **ranked_search_kwargs(config))
            logger.info("Facility knowledge bundle loaded from %s", bundle_path)
        except OKFBundleError as exc:
            logger.error("Failed to load facility knowledge bundle: %s", exc)
            _bundle = None
            _bundle_error = (
                "bundle_load_failed",
                f"The facility knowledge bundle at {bundle_path} could not be loaded: {exc}",
                [
                    f"Check that {bundle_path} exists and holds a readable OKF bundle.",
                    "Point `facility_knowledge.bundle_path` at the right directory and "
                    "run `osprey build`.",
                ],
            )

    # Tools are defined below in this module and self-register via @mcp.tool()
    # at import time — no separate tool imports needed.
    logger.info("Facility knowledge MCP server initialised")
    return mcp


def reset_bundle() -> None:
    """Clear the bundle singletons that :func:`create_server` resolves at startup.

    Both ``_bundle`` and ``_bundle_error`` are process-wide, so a test that
    starts the server hands its result to every test that runs after it in the
    same worker. A startup that recorded ``bundle_not_configured`` left that
    cause standing, and the next test asking for the genuine "the server was
    never started" branch got the earlier test's answer instead. Tests reset on
    both sides so that state stays inside the test that created it.
    """
    global _bundle, _bundle_error

    _bundle = None
    _bundle_error = None


# ---------------------------------------------------------------------------
# Tool error envelope
# ---------------------------------------------------------------------------


@contextmanager
def _tool_error_envelope(operation: str) -> Iterator[None]:
    """Wrap an MCP tool body in the cross-team standard error envelope.

    A :class:`~fastmcp.exceptions.ToolError` raised inside the body already
    carries a formatted envelope from :func:`make_error` (e.g. ``not_found``,
    ``validation_error``), so it is re-raised unchanged.  Any *other* exception
    is logged and converted into a generic ``internal_error`` envelope; because
    :func:`make_error` raises, that conversion propagates as a ``ToolError`` to
    fastmcp like every other tool error.

    This is a context manager used *inside* each tool body rather than a
    decorator, so fastmcp's signature introspection — and therefore the
    generated tool schema — is left untouched.

    Args:
        operation: Short label for the tool/operation, used in both the log
            line and the ``internal_error`` message (e.g. ``"list_concepts"``
            or ``f"read_concept {concept_id!r}"``).
    """
    try:
        yield
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("%s failed", operation)
        make_error(
            "internal_error",
            f"{operation} failed: {exc}",
            ["Check MCP server logs for details."],
        )


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def capabilities() -> str:
    """Report facility knowledge bundle capabilities.

    Returns bundle path, concept count and the sorted list of distinct concept
    types.  Does NOT require database connectivity beyond the
    already-initialised bundle singleton.

    Returns:
        JSON object with ``bundle_path``, ``count`` and ``types`` (sorted list
        of distinct ``type`` frontmatter values).
    """
    with _tool_error_envelope("capabilities"):
        bundle = _get_bundle()
        entries = bundle.list_concepts()
        # An entry read from an index carries no type; a concept no index
        # lists carries its own. Read the frontmatter of each one without.
        raw_types: set[str] = {e.type for e in entries if e.type}
        for entry in entries:
            if entry.type:
                continue
            try:
                doc = bundle.read_concept(entry.concept_id)
                t = doc.frontmatter.get("type", "")
                if t:
                    raw_types.add(str(t))
            except Exception:
                pass
        return json.dumps(
            {
                "bundle_path": str(bundle.root),
                "count": len(entries),
                "types": sorted(raw_types),
            }
        )


@mcp.tool()
async def list_concepts() -> str:
    """List all concepts in the facility knowledge bundle.

    Returns the index-level listing (concept ID, title, and optional
    description) without reading every document body — suitable for
    progressive disclosure.

    Returns:
        JSON object with a ``concepts`` list, each entry containing
        ``concept_id``, ``title``, ``description``, and ``url`` — the concept's
        link in the KNOWLEDGE panel, relative to the page the operator is on
        (see :func:`concept_url`).
    """
    with _tool_error_envelope("list_concepts"):
        bundle = _get_bundle()
        entries = bundle.list_concepts()
        return json.dumps(
            {
                "concepts": [
                    {
                        "concept_id": e.concept_id,
                        "title": e.title,
                        "description": e.description,
                        "url": concept_url(e.concept_id),
                    }
                    for e in sorted(entries, key=lambda e: e.concept_id)
                ],
                "count": len(entries),
            }
        )


@mcp.tool()
async def read_concept(concept_id: str) -> str:
    """Read a facility knowledge concept document by its OKF §2 concept ID.

    The concept ID is the file path within the bundle minus the ``.md``
    suffix, e.g. ``tables/beam_params`` or ``facility_overview``.

    Cross-links in the document body may reference concepts that do not
    exist in the bundle; the document is returned as-is (OKF §6.1 tolerance).

    Args:
        concept_id: OKF §2 path-minus-extension identifier.

    Returns:
        JSON object with ``concept_id``, ``frontmatter``, ``body``, ``url``
        — the concept's link in the KNOWLEDGE panel, relative to the page the
        operator is on (see :func:`concept_url`) — and ``images``: each
        in-bundle image the body embeds as ``{path, alt, viewable}``, with a
        ``reason`` code when it cannot be viewed (see :func:`concept_images`).
    """
    from osprey.services.facility_knowledge.okf.bundle import OKFBundleError

    with _tool_error_envelope(f"read_concept {concept_id!r}"):
        bundle = _get_bundle()
        try:
            doc = bundle.read_concept(concept_id)
        except OKFBundleError as exc:
            # Map a missing concept to not_found; any other error falls through
            # to the envelope's generic internal_error handler.
            make_error(
                "not_found",
                str(exc),
                [
                    "Use list_concepts to see available concept IDs.",
                    "Concept IDs are the file path minus .md (e.g. 'tables/users').",
                ],
            )
        return json.dumps(
            {
                "concept_id": concept_id,
                "frontmatter": doc.frontmatter,
                "body": doc.body,
                "url": concept_url(concept_id),
                "images": concept_images(bundle.root, concept_id, doc.body),
            }
        )


def concept_images(root: Path, concept_id: str, body: str) -> list[dict[str, object]]:
    """List the in-bundle images a concept body embeds, in body order.

    Each entry is ``{"path", "alt", "viewable"}`` plus ``"reason"`` when not
    viewable. A file is viewable when it exists, its leading bytes say it is an
    image type the agent may view, and it is within the size limit; ``reason``
    is the code ``view_asset`` would refuse the path with (an asset error code,
    or ``svg``). Nothing is decoded, so a viewable image can still be refused
    as unrenderable. Embeds with no bundle path (external, or leaving the
    root) are not listed.

    Args:
        root: Bundle root.
        concept_id: The concept's id, with or without a leading ``/``.
        body: The concept body.
    """
    from osprey.services.facility_knowledge.okf.assets import (
        AGENT_IMAGE_TYPES,
        AssetError,
        concept_dir,
        lookup_asset,
        scan_image_embeds,
    )

    try:
        source_dir = concept_dir(root, concept_id)
    except AssetError:
        # read_concept already found the file, so this means the two
        # resolvers disagree about the id; list nothing rather than guess.
        logger.warning("read_concept: no concept directory for %r", concept_id)
        return []

    images: list[dict[str, object]] = []
    for embed in scan_image_embeds(body, source_dir):
        if embed.path is None:
            continue
        entry: dict[str, object] = {"path": embed.path, "alt": embed.alt}
        try:
            asset = lookup_asset(root, embed.path)
        except AssetError as exc:
            reason: str | None = exc.code
        else:
            reason = None if asset.type in AGENT_IMAGE_TYPES else asset.type
        entry["viewable"] = reason is None
        if reason is not None:
            entry["reason"] = reason
        images.append(entry)
    return images


#: Largest image block :func:`view_asset` sends; ``artifact_read`` uses the same
#: cap. The run's stream ceiling
#: (:data:`osprey.agent_runner.primitives.SDK_MESSAGE_MAX_BYTES`) is sized to hold it.
MAX_IMAGE_BLOCK_BYTES = 512 * 1024


@mcp.tool()
async def view_asset(path: str) -> ToolResult:
    """Look at an image stored in the facility knowledge bundle.

    Use it for an image ``read_concept`` lists with ``viewable: true``. The
    picture is returned so you can see it; a large or wide one is sent scaled
    down, and ``scaled`` says so.

    Args:
        path: The image's bundle path relative to the root, exactly as
            ``read_concept`` lists it (e.g. ``devices/figures/bpm.png``). One
            leading ``/`` is accepted. The path is taken literally, never
            percent-decoded.

    Returns:
        A JSON block with ``path``, ``type`` and ``bytes`` (the stored file's
        type and size), ``width`` and ``height`` (of the picture sent) and
        ``scaled`` (true when the picture sent is not the stored file),
        followed by the picture. Errors carry the reason in ``details.code``:
        not_found for a missing file; validation_error for any other refusal
        (``outside_bundle``, ``dot_path``, ``symlink_escape``,
        ``not_an_image``, ``disallowed_type``, ``too_large``, ``svg``, or
        ``cannot_render`` when the picture cannot be decoded).
    """
    import base64

    from mcp.types import ImageContent, TextContent

    from osprey.imaging import render
    from osprey.services.facility_knowledge.okf.assets import (
        AGENT_IMAGE_TYPES,
        AssetError,
        lookup_asset,
        read_asset_bytes,
    )

    with _tool_error_envelope(f"view_asset {path!r}"):
        bundle = _get_bundle()
        rel = path.removeprefix("/")
        try:
            asset = lookup_asset(bundle.root, rel)
        except AssetError as exc:
            _refuse_asset(rel, exc.code, str(exc))
        if asset.type not in AGENT_IMAGE_TYPES:
            if asset.type == "svg":
                make_error(
                    "validation_error",
                    f"{rel} is an SVG image, which only the KNOWLEDGE panel can show.",
                    ["Open the concept in the KNOWLEDGE panel to see this image."],
                    details={"code": "svg", "path": rel},
                )
            _refuse_asset(rel, "disallowed_type", f"{asset.type} images cannot be viewed")

        # Read from disk on every call, never more than the limit allows.
        try:
            data = read_asset_bytes(asset)
        except AssetError as exc:
            _refuse_asset(rel, exc.code, str(exc))

        # The renderer is the validity check for every picture sent. A
        # RenderUnavailable is no verdict on the image: the envelope turns it
        # into internal_error.
        outcome = await render.render_isolated(data, max_bytes=MAX_IMAGE_BLOCK_BYTES)
        rendition = outcome.rendition
        if rendition is None:
            make_error(
                "validation_error",
                f"{rel} cannot be rendered ({outcome.reason}).",
                ["The file may be damaged; check it in the KNOWLEDGE panel."],
                details={"code": "cannot_render", "reason": outcome.reason, "path": rel},
            )

        if len(data) <= MAX_IMAGE_BLOCK_BYTES and not rendition.resized:
            sent, mime, scaled = data, asset.mime, False
        else:
            sent, mime, scaled = rendition.data, rendition.mime, True
        payload = {
            "path": rel,
            "type": asset.type,
            "bytes": len(data),
            "width": rendition.width,
            "height": rendition.height,
            "scaled": scaled,
        }
        return ToolResult(
            content=[
                TextContent(type="text", text=json.dumps(payload)),
                ImageContent(
                    type="image",
                    data=base64.b64encode(sent).decode("ascii"),
                    mimeType=mime,
                ),
            ]
        )


def _refuse_asset(path: str, code: str, message: str) -> NoReturn:
    """Raise the error envelope for an asset refusal carrying *code*."""
    if code == "not_found":
        make_error(
            "not_found",
            f"No image at {path}.",
            ["Use read_concept to list the images a concept embeds."],
            details={"code": code, "path": path},
        )
    make_error(
        "validation_error",
        f"{path} cannot be viewed ({code}: {message}).",
        ["Use read_concept to list the images a concept embeds and which are viewable."],
        details={"code": code, "path": path},
    )


@mcp.tool()
async def search(query: str) -> str:
    """Search the facility knowledge bundle for a query string.

    The bundle answers in one of two modes, and every result says which one it
    came from through its ``score`` field.

    **Ranked** (``score`` is a number) - a search sidecar indexes the bundle and
    answered, so the query was a hybrid keyword-plus-semantic one: a paraphrase
    finds the concept that answers it, and results come back in descending
    relevance order.  The score is an ordering signal derived from rank
    (1.0, 0.5, 0.33 ...), **not** a calibrated relevance probability - do not
    threshold it against a fixed number and do not compare it across queries.
    ``snippet`` is the sidecar's line-numbered excerpt centred on the match.

    **Fallback** (``score`` is ``null``) - no sidecar is configured, or the one
    that is could not answer.  The query degrades to a case-insensitive
    substring match over each concept's frontmatter values and body text, so
    only literal occurrences are found and the order is filesystem traversal
    order, not relevance.  ``snippet`` is then the first 200 characters of the
    body, which need not contain the query at all.

    Reserved index/log files are never returned by either mode.

    Args:
        query: Natural language in ranked mode; a literal substring in
            fallback mode (case-insensitive).

    Returns:
        JSON object with ``query``, ``count``, and a ``results`` list.  Each
        entry has ``concept_id``, ``title``, ``description``, ``score``
        (number when ranked, ``null`` in fallback mode), ``snippet``, and
        ``url`` — the concept's link in the KNOWLEDGE panel, relative to the
        page the operator is on (see :func:`concept_url`).
    """
    with _tool_error_envelope(f"search for query {query!r}"):
        bundle = _get_bundle()
        matches = bundle.search(query)
        return json.dumps(
            {
                "query": query,
                "results": [
                    {
                        "concept_id": m.concept_id,
                        "title": m.document.frontmatter.get("title", m.concept_id),
                        "description": m.document.frontmatter.get("description", ""),
                        "score": m.score,
                        # The ranked backend centres its excerpt on the match;
                        # the fallback produces none, so lead with the body.
                        "snippet": m.snippet or m.document.body[:200].strip(),
                        "url": concept_url(m.concept_id),
                    }
                    for m in matches
                ],
                "count": len(matches),
            }
        )


@mcp.tool()
async def draft_concept(
    concept_id: str,
    doc_type: str,
    title: str,
    description: str,
    body: str,
    extra_frontmatter: str = "{}",
) -> str:
    """Write or update a facility knowledge concept document.

    Creates or replaces the ``.md`` file for *concept_id* in the bundle.
    The document is validated at the ``"authoring"`` level before
    writing: ``type``, ``title``, and ``description`` must all be non-empty.
    The file is written atomically (temp file plus rename), and the bundle's
    ``.qmd-touch`` freshness marker is then rewritten — also atomically — so a
    search sidecar re-indexes the new document promptly rather than waiting for
    its next interval sweep.

    **Human approval required** — this tool is listed in the ``approval``
    config under ``draft_concept: always``.  The OSPREY ``PreToolUse`` hook
    intercepts the call and prompts for operator confirmation before the
    filesystem write occurs.  If the operator rejects, the hook blocks the
    call and this function is never invoked.

    **Collision policy** — the effective policy is last-write-wins.  Because
    this function contains no ``await`` points — the document write and the
    marker rewrite are both synchronous — the asyncio event loop never yields
    mid-call; approval-gated calls are therefore serialised in practice and each
    overwrites the previous file.  ``_drafts_in_flight`` is kept as a latent
    defense-in-depth guard in case the write path ever acquires an ``await``;
    it does not fire under the current execution model.

    Last-write-wins spans **users**, not just calls: several operators may run
    their own agent against one shared bundle, and that set is only serialised
    within a single server process.  Two users drafting the same concept ID
    still each write a whole, valid document — the atomic rename rules out a
    torn file — but the later write silently supersedes the earlier one, and
    ``_drafts_in_flight`` cannot detect the cross-process case.  Concurrent
    edits to one concept must be coordinated outside this tool.

    Args:
        concept_id: OKF §2 path-minus-extension identifier for the concept to
            write, e.g. ``accelerator_overview`` or ``tables/beam_params``.
            Must not escape the bundle root (path traversal is rejected).
        doc_type: Value for the ``type`` frontmatter field (e.g.
            ``facility_overview``, ``data_table``, ``reference``).
        title: Human-readable display name for the concept.
        description: One-sentence summary used in index listings and search
            snippets.
        body: Markdown body text that follows the frontmatter block.
        extra_frontmatter: JSON object of additional frontmatter key/value
            pairs to merge alongside ``type``, ``title``, and ``description``.
            Defaults to ``{}``.

    Returns:
        JSON object with ``concept_id``, ``path`` (absolute path written),
        ``status: "written"``, and ``touch_marker`` — ``"updated"`` when the
        freshness marker was rewritten, ``"failed"`` when it could not be (the
        document is still written; indexing then waits for the sweep).

    Raises:
        ToolError: On validation failure, path traversal, bundle not
            initialised, or I/O error.
    """
    from osprey.services.facility_knowledge.okf.bundle import OKFBundleError
    from osprey.services.facility_knowledge.okf.document import OKFDocument, OKFDocumentError

    with _tool_error_envelope(f"draft_concept {concept_id!r}"):
        bundle = _get_bundle()

        # Collision guard: reject concurrent drafts for the same concept ID.
        if concept_id in _drafts_in_flight:
            make_error(
                "draft_conflict",
                f"A draft for concept {concept_id!r} is already in progress.",
                [
                    "Wait for the current draft to complete before submitting another.",
                    "Sequential re-drafts are allowed (last-approved-wins).",
                ],
            )

        # Parse extra_frontmatter JSON before acquiring the lock.
        try:
            extra: dict = json.loads(extra_frontmatter) if extra_frontmatter.strip() else {}
        except json.JSONDecodeError as exc:
            make_error(
                "validation_error",
                f"extra_frontmatter is not valid JSON: {exc}",
                ['Pass a JSON object, e.g. \'{"tags": ["epics"]}\'. Use "{}" for no extras.'],
            )
        if not isinstance(extra, dict):
            make_error(
                "validation_error",
                "extra_frontmatter must be a JSON object, not an array or scalar.",
                ['Use a JSON object, e.g. \'{"resource": "https://example.com"}\'.'],
            )

        _drafts_in_flight.add(concept_id)
        try:
            # Build the document — reserved keys win over extra_frontmatter.
            frontmatter = {**extra, "type": doc_type, "title": title, "description": description}
            doc = OKFDocument(frontmatter=frontmatter, body=body)

            # Validate at authoring level before touching the filesystem.
            try:
                doc.validate("authoring")
            except OKFDocumentError as exc:
                make_error(
                    "validation_error",
                    str(exc),
                    [
                        "Provide non-empty type, title, and description.",
                    ],
                )

            # Resolve path — OKFBundle.resolve_concept_path enforces containment.
            try:
                target = bundle.resolve_concept_path(concept_id)
            except OKFBundleError as exc:
                make_error(
                    "path_traversal",
                    str(exc),
                    ["Use a relative path within the bundle (e.g. 'tables/beam_params')."],
                )

            # A nested id's directories inherit the bundle's setgid group, but
            # their permission bits would come from the umask.
            ensure_shared_dir(target.parent)

            # Replaced whole, so a concurrent reader never sees a half-written
            # doc. atomic_replace is synchronous: no await point opens here. Read
            # by every entitled web-terminal container, each under its own uid,
            # through the bundle's setgid group.
            atomic_replace(
                target, doc.serialize().encode("utf-8"), mode=SHARED_FILE_MODE, sync="required"
            )

            # Advance the freshness marker so a search sidecar re-indexes the
            # bundle promptly instead of waiting out its full fallback sweep.
            marker_updated = _touch_bundle_marker(bundle.root)

            logger.info("draft_concept: wrote %s → %s", concept_id, target)
            return json.dumps(
                {
                    "concept_id": concept_id,
                    "path": str(target),
                    "status": "written",
                    "touch_marker": "updated" if marker_updated else "failed",
                }
            )
        finally:
            _drafts_in_flight.discard(concept_id)
