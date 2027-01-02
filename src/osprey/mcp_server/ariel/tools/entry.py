"""MCP tools: entry_get + entry_create — logbook entry CRUD.

PROMPT-PROVIDER: Tool docstrings are static prompts visible to the agent.
  Future: source from FrameworkPromptProvider.get_logbook_search_prompt_builder()
  Facility-customizable: shift identifiers, attachment limits, logbook name
  conventions
"""

import json
import logging
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import anyio
from fastmcp.exceptions import ToolError

from osprey.mcp_server.ariel.server import (
    ARIEL_NATIVE_SOURCE_SYSTEM,
    build_entry_url,
    make_error,
    mcp,
    screen_record_fields,
    without_channel_names,
)
from osprey.mcp_server.ariel.server_context import get_ariel_context
from osprey.mcp_server.ariel.tools.search_envelope import serialize_page
from osprey.mcp_server.errors import MISSING_KEY, refuse_nothing_answered
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.services.ariel_search.atomic_json import atomic_write_json
from osprey.services.ariel_search.attachments.compose import caption_model_id
from osprey.services.ariel_search.attachments.summaries import (
    build_attachment_summaries,
    file_source_for,
)
from osprey.services.ariel_search.entry_fields import (
    FOLLOWS_UP_KEY,
    MAX_LISTED_CHOICES,
    EntryFieldDeclarationError,
    EntryFieldError,
    check_follows_up,
    entry_field_descriptors,
    resolve_entry_write,
    validate_entry_fields,
)
from osprey.services.ariel_search.models import SyncStatus, with_sync_status
from osprey.utils.owner_header import owner_from_header
from osprey_connectors.identity import acting_identity

if TYPE_CHECKING:
    from osprey.services.ariel_search.models import EnhancedLogbookEntry, EntryAttachment
    from osprey.services.ariel_search.search.base import ParameterDescriptor

logger = logging.getLogger("osprey.mcp_server.ariel.tools.entry")


def ariel_panel_url(route: str) -> str:
    """Return the ARIEL web page URL that opens ``route`` (the part after ``#``).

    The base defaults to the web terminal's origin-relative proxy path for the
    ARIEL panel. The web terminal embeds the panel at /panel/ariel and resolves
    this URL with `new URL(url, origin)`, so a relative path loads through the
    proxy in both the clickable link and the auto-focus iframe. An absolute
    container-internal address (e.g. 127.0.0.1:10300, the ariel slot at the
    default port base) is unreachable from the user's browser. Set
    ARIEL_WEB_URL to an absolute base only for standalone (non-proxied) ARIEL
    deployments.
    """
    base_url = os.environ.get("ARIEL_WEB_URL", "/panel/ariel")
    return f"{base_url}/#{route}"


async def _focus_ariel_panel(url: str) -> tuple[bool, str, str]:
    """Ask the web terminal to open the Logbook (ARIEL) panel at ``url``.

    An ``open {member: "ariel", url}`` op through the op helper, run off the
    event loop because it waits for the dock to apply it. Only the dock
    client's confirmation counts as shown: a refusal, a missing web terminal,
    an error or an answer that is not a confirmation is logged and returned as
    not shown, and the caller's ``url`` is then the operator's way in.

    Returns:
        ``(shown, reason, detail)``: ``(True, "", "")`` when the dock applied
        the open, else ``False`` with the refusal's reason (``no_dock_client``,
        ``no_web_terminal``, ...), ``"error"`` or ``"unconfirmed"``, and its text.
    """
    try:
        from osprey.mcp_server.http import panel_op

        outcome = await anyio.to_thread.run_sync(panel_op, "open", {"member": "ariel", "url": url})
    except ToolError:
        raise
    except Exception as exc:
        logger.warning("Logbook panel open of %s failed: %s", url, exc, exc_info=True)
        return False, "error", str(exc)
    if isinstance(outcome, dict) and outcome.get("ok") is True:
        return True, "", ""
    if isinstance(outcome, dict):
        reason = str(outcome.get("reason") or "unconfirmed")
        detail = str(outcome.get("detail") or "")
    else:
        reason, detail = "unconfirmed", "the web terminal gave no answer"
    logger.warning("Logbook panel open of %s was not confirmed: %s %s", url, reason, detail)
    return False, reason, detail


def _get_drafts_dir() -> Path:
    """Resolve the drafts directory at call time (not import time)."""
    from osprey_connectors.workspace import resolve_shared_data_root

    return resolve_shared_data_root() / "drafts"


@mcp.tool()
async def entry_get(
    entry_id: str,
) -> str:
    """Get a single logbook entry by its ID.

    Args:
        entry_id: The unique entry identifier.

    Returns:
        JSON with the full entry data, or a not_found error. An entry with
        screen records carries `record_count` and `channel_count`, and
        `metadata.screen_records` says which screen each record `n` shows;
        entry_screen_record reads a record.
    """
    if not entry_id or not entry_id.strip():
        return make_error(
            "validation_error",
            "entry_id is required.",
            ["Provide a valid entry ID."],
        )

    try:
        registry = get_ariel_context()
        service = await registry.service()

        entry = await service.repository.get_entry(entry_id)
        if not entry:
            return make_error(
                "not_found",
                f"Entry {entry_id} not found.",
                [
                    "Check the entry_id is correct.",
                    "Use keyword_search/semantic_search or browse to find valid entry IDs.",
                ],
            )

        from osprey.services.ariel_search.database.repository import read_attachment_rows

        config = registry.config
        view_enabled = config.attachments.view_enabled
        summaries: list[dict[str, Any]] = []
        if view_enabled:
            # A failing reader reads as a store without copy state: the fallback
            # summaries, never an error envelope.
            rows_map = await read_attachment_rows(service.repository, [entry["entry_id"]])
            summaries = build_attachment_summaries(
                entry,
                None if rows_map is None else rows_map.get(entry["entry_id"], []),
                None,
                (),
                file_source=file_source_for(config),
                full_captions=True,
                model_id=caption_model_id(config),
            )

        # TypedDict -- dict access, not attribute access. Localize the three
        # timestamp fields through the shared egress helper so single-entry get
        # matches search/browse (serialize_entry) instead of emitting raw UTC.
        from osprey.utils.facility import to_facility_iso

        result: dict[str, Any] = {
            "entry_id": entry["entry_id"],
            "source_system": entry["source_system"],
            "timestamp": to_facility_iso(entry["timestamp"]),
            "author": entry.get("author", ""),
            "raw_text": entry["raw_text"],
            # With the view off the stored items go out as stored.
            "attachments": summaries if view_enabled else entry.get("attachments", []),
            "metadata": without_channel_names(entry.get("metadata", {})),
            "summary": entry.get("summary"),
            "keywords": entry.get("keywords", []),
            "created_at": to_facility_iso(entry["created_at"]),
            "updated_at": to_facility_iso(entry["updated_at"]),
            **screen_record_fields(entry.get("metadata")),
        }
        if summaries:
            result["attachment_count"] = len(summaries)
        entry_url = build_entry_url(entry["entry_id"], metadata=entry.get("metadata"))
        if entry_url is not None:
            result["entry_url"] = entry_url
        spans = entry.get("facility_refs")
        if isinstance(spans, list):
            from osprey_facility.references import FacilityReference, resolved_references

            result["facility_references"] = resolved_references(
                [FacilityReference.from_json(span) for span in spans],
                service.repository.facility_records,
            )
        return json.dumps(result, default=str)

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("entry_get failed")
        return make_error(
            "internal_error",
            f"Failed to get entry: {exc}",
            ["Check ARIEL database connectivity."],
        )


@mcp.tool()
async def entries_by_ids(
    entry_ids: list[str],
) -> str:
    """Get multiple logbook entries by their IDs in a single call.

    Efficient batch retrieval for reading entries found via search. Each entry
    carries more of its text than a search result does; an entry cut short is
    marked `raw_text_truncated`, and `entry_get` returns it whole. Each entry
    lists only its first few attachment summaries, with `attachment_count`
    giving the total; call `entry_get` for the full attachment list.

    Args:
        entry_ids: List of entry IDs to retrieve (max 50 per call).

    Returns:
        JSON with the found entries under ``entries`` and, under ``missing``,
        each requested ID that does not exist (mapped to ``null``; ``{}`` when
        every ID was found); see the Partial Answers contract page.
        When no ID exists the call is refused as ``nothing_answered``.
    """
    if not entry_ids:
        return make_error(
            "validation_error",
            "entry_ids list is empty.",
            ["Provide at least one entry ID."],
        )

    if len(entry_ids) > 50:
        return make_error(
            "validation_error",
            f"Too many entry IDs ({len(entry_ids)}). Maximum is 50 per call.",
            ["Split into multiple calls of 50 or fewer IDs."],
        )

    try:
        registry = get_ariel_context()
        service = await registry.service()

        entries = await service.repository.get_entries_by_ids(entry_ids)

        # The repository gives no text for an id it does not hold.
        found = {entry["entry_id"] for entry in entries}
        missing = {entry_id: None for entry_id in dict.fromkeys(entry_ids) if entry_id not in found}
        if not entries:
            refuse_nothing_answered("entries_by_ids", "entries", missing)

        # A batch read carries more of each entry than a search result; a cut entry says so.
        config = registry.config
        entries_out = await serialize_page(
            entries, config, service.repository, text_limit=config.entry_text.read_chars
        )

        return json.dumps(
            {"entries": entries_out, MISSING_KEY: missing},
            default=str,
        )

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("entries_by_ids failed")
        return make_error(
            "internal_error",
            f"Failed to get entries: {exc}",
            ["Check ARIEL database connectivity."],
        )


@mcp.tool()
async def entry_open(
    entry_id: str,
    attachment_id: str | None,
) -> str:
    """Show a logbook entry to the operator in the Logbook panel.

    Opens the entry's detail card in the Logbook (ARIEL) web panel and brings the panel
    to the front. With `attachment_id` it also opens that picture enlarged,
    when the picture is one of this entry's and `viewable`. Use it whenever
    the operator asks to see an entry or one of its pictures; it reads no
    picture into this conversation and writes nothing.

    Args:
        entry_id: The entry to show, as listed by a search, browse or entry_get.
        attachment_id: Required, may be null. The `attachment_id` of this
            entry's picture whenever this conversation holds one (a picture
            viewed, or one a subagent's reply listed next to the entry id),
            even when the operator asks only for the entry; null only when no
            picture of this entry came up. For example
            "att-0123456789abcdef01234567".

    Returns:
        JSON with `entry_id`, `attachment_id`, `opened` ("entry" or
        "entry_and_picture"), `shown`, `pictures` (the `attachment_id` and
        `filename` of each viewable picture of the entry; absent while the
        attachment view is off), the panel `url` and a `message`. `shown` is
        true only when the web terminal confirmed the panel shows the entry.
        Otherwise the result has `status: "not_shown"`, a `reason`, and
        `operator_link` in place of `url`: the address to give the operator. Not
        shown describes this call only; a later request to open the entry calls
        entry_open again.
        Opened without `attachment_id`, the message names the entry's viewable
        pictures, so a call that left out the picture under discussion can be
        repeated with it. Errors:
        validation_error for a missing entry id or a malformed attachment id,
        not_found for an unknown entry or an attachment that is not the
        entry's.
    """
    import re
    from urllib.parse import quote

    from osprey.services.ariel_search.attachments import ATTACHMENT_ID_RE

    if not isinstance(entry_id, str) or not entry_id.strip():
        make_error("validation_error", "entry_id is required.", ["Provide a valid entry ID."])
    if attachment_id is not None and (
        not isinstance(attachment_id, str) or re.fullmatch(ATTACHMENT_ID_RE, attachment_id) is None
    ):
        make_error(
            "validation_error",
            "attachment_id is not a valid attachment id",
            ["Read attachment_id values from the attachments of entry_get or a search result."],
        )

    try:
        registry = get_ariel_context()
        service = await registry.service()

        entry = await service.repository.get_entry(entry_id)
        if not entry:
            make_error(
                "not_found",
                f"Entry {entry_id} not found.",
                [
                    "Check the entry_id is correct.",
                    "Use keyword_search/semantic_search or browse to find valid entry IDs.",
                ],
            )

        config = registry.config
        view_enabled = config.attachments.view_enabled
        summaries: list[dict] = []
        if view_enabled or attachment_id is not None:
            from osprey.services.ariel_search.database.repository import read_attachment_rows

            rows_map = await read_attachment_rows(service.repository, [entry["entry_id"]])
            summaries = build_attachment_summaries(
                entry,
                None if rows_map is None else rows_map.get(entry["entry_id"], []),
                None,
                (),
                file_source=file_source_for(config),
                full_captions=False,
                model_id=caption_model_id(config),
            )
        pictures = [
            {"attachment_id": item["attachment_id"], "filename": item.get("filename")}
            for item in summaries
            if view_enabled and item.get("viewable") and item.get("attachment_id")
        ]

        route = f"sel={quote(entry['entry_id'], safe='')}"
        opened = "entry"
        message = f"The Logbook panel shows entry {entry['entry_id']}."
        if attachment_id is None and pictures:
            listed = ", ".join(f"{p['filename']} ({p['attachment_id']})" for p in pictures)
            message += (
                f" Its pictures are listed on the entry card, none enlarged: {listed}. If this "
                "conversation holds the attachment_id of one of them, call entry_open again "
                "with it, so the operator sees that picture enlarged."
            )
        if attachment_id is not None:
            summary = next(
                (item for item in summaries if item.get("attachment_id") == attachment_id), None
            )
            if summary is None:
                make_error(
                    "not_found",
                    f"Entry {entry['entry_id']} has no attachment with this attachment_id.",
                    ["Read attachment_id values from this entry's attachments in entry_get."],
                )
            if summary.get("viewable"):
                route += f"&att={attachment_id}"
                opened = "entry_and_picture"
                message = (
                    f"The Logbook panel shows entry {entry['entry_id']} with picture "
                    f"{attachment_id} enlarged."
                )
            else:
                message += (
                    f" Picture {attachment_id} is not viewable, so it is listed on the "
                    "entry card but not enlarged."
                )

        url = ariel_panel_url(route)
        shown, reason, detail = await _focus_ariel_panel(url)
        result: dict = {
            "entry_id": entry["entry_id"],
            "attachment_id": attachment_id,
            "opened": opened,
            "shown": shown,
            "url": url,
            "message": f"{message} If no Logbook panel is in view, open {url}",
        }
        if not shown:
            # What this call did, and nothing that reads as standing: the address goes to
            # the operator under its own key, never as a url another tool could take.
            why = f" ({detail.rstrip('.')})" if detail else ""
            result["status"] = "not_shown"
            result["reason"] = reason
            result["operator_link"] = result.pop("url")
            result["message"] = "\n".join(
                (
                    f"Entry {entry['entry_id']} is not on screen: the Logbook panel did not "
                    f"confirm this call{why}.",
                    "A later request to open this entry calls entry_open again.",
                    "Tell the operator the entry did not open; operator_link is its address "
                    "for their browser.",
                )
            )
        if view_enabled:
            result["pictures"] = pictures
        return json.dumps(result)

    except ToolError:
        raise
    except Exception:
        logger.exception("entry_open failed")
        make_error(
            "internal_error",
            "Failed to open the entry.",
            ["Check ARIEL database connectivity."],
        )


def _entry_field_refusal(
    exc: EntryFieldError, descriptors: list["ParameterDescriptor"]
) -> NoReturn:
    """Raise the ``validation_error`` for one invalid entry field.

    The envelope names the field; for a ``select`` it also lists up to
    :data:`MAX_LISTED_CHOICES` of the allowed values.
    """
    details: dict[str, Any] = {"field": exc.field}
    for descriptor in descriptors:
        if descriptor.name == exc.field and descriptor.param_type == "select":
            allowed = [str(option.get("value")) for option in descriptor.options or []]
            details["allowed"] = allowed[:MAX_LISTED_CHOICES]
    make_error(
        "validation_error",
        exc.message,
        ["Correct the named field; capabilities lists each entry field and its values."],
        details=details,
    )


async def _check_entry_fields(
    fields: dict[str, Any] | None, *, partial: bool
) -> tuple[list["ParameterDescriptor"], dict[str, Any]]:
    """Look up the declared entry fields and check ``fields`` against them.

    Nothing is checked live: a ``dynamic_select`` value is checked for its
    type only. An undeclared key is refused.

    Args:
        fields: The submitted values keyed by field name.
        partial: Accept a missing required value (draft mode).

    Returns:
        The declarations and the coerced declared values.
    """
    try:
        config = get_ariel_context().config
    except RuntimeError:
        descriptors: list[ParameterDescriptor] = []
    else:
        try:
            descriptors = entry_field_descriptors(config)
        except EntryFieldDeclarationError as exc:
            return make_error(
                "internal_error",
                exc.message,
                ["The facility adapter declares its entry fields wrongly; check its definition."],
                details={"field": exc.field},
            )
    try:
        declared = await validate_entry_fields(
            None, descriptors, fields or {}, partial=partial, check_live=False, strict=True
        )
    except EntryFieldError as exc:
        return _entry_field_refusal(exc, descriptors)
    return descriptors, declared


async def _check_parent(follows_up: str | None) -> str | None:
    """The checked parent id of a follow-up, or ``None`` for a standalone entry.

    The same check every write path runs (:func:`check_follows_up`): the id
    must name an entry ARIEL holds. A refusal is a validation error naming
    ``follows_up``.
    """
    if follows_up is None or follows_up == "":
        return None
    service = await get_ariel_context().service()
    try:
        return await check_follows_up({FOLLOWS_UP_KEY: follows_up}, service.repository.get_entry)
    except EntryFieldError as exc:
        return make_error(
            "validation_error",
            exc.message,
            ["Pass the entry_id of an existing entry, as listed by a search or entry_get."],
            details={"field": exc.field},
        )


def _draft_owner() -> str | None:
    """The account a draft of this process belongs to, as the web terminal names it."""
    return owner_from_header(acting_identity())


def _draft_reply(draft_id: str, url: str, done: str) -> str:
    return json.dumps(
        {
            "draft_id": draft_id,
            "url": url,
            "message": f"{done} Open the URL to review and submit: {url}",
        }
    )


def _check_only_adds_files(*, draft: bool, files: bool, values: dict[str, Any]) -> None:
    """Refuse a call with ``add_to_open_draft`` unless it adds files and does nothing else.

    Args:
        draft: The call's ``draft``.
        files: Whether the call names a file or an artifact.
        values: The arguments that set a value of an entry, by name.
    """
    if not draft:
        make_error(
            "validation_error",
            "add_to_open_draft adds to a draft; it cannot be combined with draft=False.",
            ["Omit draft, or omit add_to_open_draft to write a new entry directly."],
        )
    if unused := [name for name, value in values.items() if value]:
        make_error(
            "validation_error",
            f"add_to_open_draft leaves the draft's own values as they are; "
            f"it does not take {', '.join(unused)}.",
            ["Pass only file_paths and artifact_ids, or create a new draft."],
            details={"arguments": unused},
        )
    if not files:
        make_error(
            "validation_error",
            "add_to_open_draft needs file_paths or artifact_ids.",
            ["Pass the record_path and the image_path of the capture as file_paths."],
        )


async def _add_to_open_draft(files: list["EntryAttachment"]) -> str:
    """Add files to the operator's open draft and show it; the reply of ``entry_create``."""
    from osprey.interfaces.ariel.api.drafts import DraftRefusal, add_files_to_draft, open_draft

    caller = _draft_owner()
    drafts_dir = _get_drafts_dir()

    def add() -> str | None:
        draft_id = open_draft(caller, drafts_dir=drafts_dir)
        if draft_id is not None:
            add_files_to_draft(
                draft_id,
                [(file.filename, file.data) for file in files],
                caller=caller,
                drafts_dir=drafts_dir,
            )
        return draft_id

    try:
        draft_id = await anyio.to_thread.run_sync(add)
    except DraftRefusal as refusal:
        if refusal.code == "too_many":
            make_error(
                "validation_error",
                f"The open draft cannot take these files: {refusal.detail}.",
                ["Nothing was added. Create a new draft for them, without add_to_open_draft."],
                details={"code": "too_many"},
            )
        draft_id = None  # sent or discarded since it was looked up
    except Exception as exc:
        logger.exception("entry_create (add to the open draft) failed")
        make_error(
            "internal_error",
            f"Failed to add to the open draft: {exc}",
            ["Check that _agent_data/drafts/ is writable."],
        )
    if draft_id is None:
        make_error(
            "validation_error",
            "There is no open draft with a logged screen or tool.",
            ["Create a draft: pass subject and details, without add_to_open_draft."],
            details={"code": "no_open_draft"},
        )
    url = ariel_panel_url(f"create?draft={draft_id}")
    await _focus_ariel_panel(url)
    return _draft_reply(draft_id, url, f"{len(files)} file(s) added to draft {draft_id}.")


@mcp.tool()
async def entry_create(
    subject: str = "",
    details: str = "",
    author: str | None = None,
    logbook: str | None = None,
    shift: str | None = None,
    tags: list[str] | None = None,
    file_paths: list[str] | None = None,
    artifact_ids: list[str] | None = None,
    draft: bool = True,
    fields: dict[str, Any] | None = None,
    follows_up: str | None = None,
    add_to_open_draft: bool = False,
) -> str:
    """Create a new logbook entry, optionally with file attachments.

    By default (draft=True), this creates a draft that pre-fills the ARIEL
    web form so a human can review, edit, and submit. Set draft=False to
    write directly to the database without human review.

    When the new entry follows up an existing one (a reply, a later
    observation, a fix for a reported fault), pass that entry's id as
    `follows_up`: the Logbook threads it under its parent.

    To put a further screen or tool into the draft the operator already has
    open, pass its files with `add_to_open_draft`.

    Args:
        subject: Entry subject/title (required, except with add_to_open_draft).
        details: Entry body/details (required, except with add_to_open_draft).
        author: Author name (default: "Anonymous").
        logbook: Logbook name to file under.
        shift: Shift or run-block identifier as your facility names it (free-form).
        tags: List of tags for the entry.
        file_paths: Local file paths to attach (max 10 MB each). To log a
            screen or tool that was captured, pass both the `record_path` and
            the `image_path` of its capture: the picture shows it, the record
            keeps its channels and values searchable. An entry holds up to 8
            screen and tool records.
        artifact_ids: Artifact IDs from the gallery to attach. HTML artifacts
            (e.g. Plotly plots) are auto-converted to PNG.
        draft: If True (default), create a draft for human review in the web UI.
            If False, write directly to the database.
        fields: Values for the facility's entry fields, keyed by the names
            ``capabilities`` lists under ``entry_fields``. An undeclared name or
            a wrong value is refused naming the field. A draft may leave a
            required field empty; a direct write may not.
        follows_up: The entry_id of the entry this one follows up (a reply,
            a later observation, a resolution). Set it whenever the new entry
            continues an existing one: the Logbook threads it under that
            parent ("Follows up" / "Follow-ups"), exactly as the operator's own
            Follow up does. An id ARIEL does not hold is refused naming
            follows_up. Omit it for a standalone entry.
        add_to_open_draft: If True, create nothing and add the files to the open
            draft: the operator's newest unsent draft made from a logged CANOPY
            screen or tool, in the viewer or by this tool. Its subject, details
            and other values stay as they are: subject and details are ignored,
            and of the other arguments only file_paths and artifact_ids are
            accepted. Refused, with the reason in `details.code`, when there is
            no such draft (no_open_draft) and when it would hold more than 8
            records (too_many).

    Returns:
        JSON with draft_id and URL (draft mode), or entry_id and confirmation (direct mode).
    """
    if add_to_open_draft:
        _check_only_adds_files(
            draft=draft,
            files=bool(file_paths or artifact_ids),
            values={
                "author": author,
                "logbook": logbook,
                "shift": shift,
                "tags": tags,
                "fields": fields,
                "follows_up": follows_up,
            },
        )
    elif not subject or not subject.strip():
        return make_error(
            "validation_error",
            "subject is required.",
            ["Provide a subject/title for the entry."],
        )
    elif not details or not details.strip():
        return make_error(
            "validation_error",
            "details is required.",
            ["Provide details/body for the entry."],
        )

    # --- Check declared entry fields before anything is written ---
    descriptors: list[ParameterDescriptor] = []
    declared: dict[str, Any] = {}
    if fields or not draft:
        descriptors, declared = await _check_entry_fields(fields, partial=draft)

    # --- Check the parent before anything is written, in both modes ---
    parent_id = await _check_parent(follows_up)

    # --- Resolve artifact_ids to file paths (both modes) ---
    artifact_paths: list[str] = []
    if artifact_ids:
        from osprey.agent_runner.artifact_resolve import resolve_artifact_paths
        from osprey.mcp_server.export.converter import PlaywrightNotInstalledError

        # Refused in both modes: a draft written without the artifact would
        # reach the logbook without it once a human submits it.
        try:
            artifact_paths = await resolve_artifact_paths(artifact_ids)
        except ValueError as exc:
            return make_error(
                "validation_error",
                str(exc),
                ["Check artifact IDs via the gallery or artifact_register output."],
            )
        except ToolError:
            raise
        except PlaywrightNotInstalledError as exc:
            return make_error(
                "dependency_missing",
                str(exc),
                [
                    "An entry without the artifact, or with an image or PDF artifact, needs no browser."
                ],
            )
        except Exception as exc:
            logger.warning("Artifact resolution failed: %s", exc)
            return make_error(
                "internal_error",
                f"Failed to resolve artifacts: {exc}",
                ["Check MCP server logs for details."],
            )

    # Merge artifact-resolved paths with explicit file_paths (used by both modes)
    all_file_paths = list(file_paths or []) + artifact_paths

    # Resolve relative paths to absolute so downstream consumers always get
    # a usable path regardless of their working directory.
    all_file_paths = [str(Path(p).resolve()) for p in all_file_paths]

    # Read and checked in both modes, before anything is written.
    read_files: list[EntryAttachment] = []
    files: list[EntryAttachment] = []
    has_record = False
    if all_file_paths:
        from osprey.services.ariel_search.attachments import (
            AttachmentValidationError,
            ScreenRecordsFile,
            collect_screen_records,
            read_entry_attachment,
        )

        try:
            read_files = [read_entry_attachment(path) for path in all_file_paths]
        except AttachmentValidationError as exc:
            return make_error(
                "validation_error",
                str(exc),
                ["Check file path and ensure file is under 10 MB."],
            )
        if add_to_open_draft:
            return await _add_to_open_draft(read_files)
        try:
            files = await collect_screen_records(read_files)
        except AttachmentValidationError as exc:
            return make_error(
                "validation_error",
                str(exc),
                ["Attach fewer records, or split them over several entries."],
            )
        has_record = any(isinstance(file, ScreenRecordsFile) for file in files)

    # --- Draft mode: write a JSON file for the web UI to pick up ---
    if draft:
        try:
            draft_id = f"draft-{uuid.uuid4().hex[:12]}"

            drafts_dir = _get_drafts_dir()
            drafts_dir.mkdir(parents=True, exist_ok=True)
            from osprey.mcp_server.session import gather_session_metadata

            draft_metadata: dict[str, Any] = {
                "session_metadata": gather_session_metadata("ariel-mcp"),
            }
            if parent_id:
                # The compose sheet forwards the draft's metadata on submit, so
                # the entry threads under its parent as a Follow up does.
                draft_metadata[FOLLOWS_UP_KEY] = parent_id
            draft_data: dict[str, Any] = {
                "draft_id": draft_id,
                "subject": subject.strip(),
                "details": details.strip(),
                "author": author,
                "logbook": logbook,
                "shift": shift,
                "tags": tags or [],
                "metadata": draft_metadata,
            }
            if fields:
                draft_data["fields"] = declared
            if has_record:
                from osprey.interfaces.ariel.api.drafts import FROM_SCREEN_KEY, OWNER_KEY

                # What makes it the open draft, here and in the viewer.
                draft_data[OWNER_KEY] = _draft_owner()
                draft_data[FROM_SCREEN_KEY] = True
            filepath = drafts_dir / f"{draft_id}.json"
            try:
                if read_files:
                    from osprey.interfaces.ariel.api.drafts import stage_draft_files

                    # The draft keeps its own copies: a capture can be gone before a
                    # human submits.
                    draft_data["attachment_paths"] = await anyio.to_thread.run_sync(
                        lambda: stage_draft_files(
                            draft_id,
                            [(file.filename, file.data) for file in read_files],
                            drafts_dir=drafts_dir,
                        )
                    )
                atomic_write_json(filepath, draft_data)
            except Exception:
                shutil.rmtree(drafts_dir / draft_id, ignore_errors=True)
                raise

            url = ariel_panel_url(f"create?draft={draft_id}")

            logger.info("Draft %s created at %s", draft_id, filepath)

            await _focus_ariel_panel(url)

            return _draft_reply(draft_id, url, f"Draft {draft_id} created.")
        except ToolError:
            raise
        except Exception as exc:
            logger.exception("entry_create (draft) failed")
            return make_error(
                "internal_error",
                f"Failed to create draft: {exc}",
                ["Check that _agent_data/drafts/ is writable."],
            )

    # --- Direct mode: write straight to the database ---

    try:
        from osprey.mcp_server.session import gather_session_metadata

        registry = get_ariel_context()
        service = await registry.service()

        resolved = resolve_entry_write(
            descriptors,
            declared,
            logbook=logbook,
            shift=shift,
            tags=tags or [],
            created_via="ariel-mcp",
            session_metadata=gather_session_metadata("ariel-mcp"),
            follows_up=parent_id,
        )

        entry_id = f"ariel-{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC)

        entry: EnhancedLogbookEntry = {
            "entry_id": entry_id,
            "source_system": ARIEL_NATIVE_SOURCE_SYSTEM,
            "timestamp": now,
            "author": author or "Anonymous",
            "raw_text": f"{subject}\n\n{details}",
            "attachments": [],
            # ARIEL-native: the facility logbook has no page for it.
            "metadata": with_sync_status(resolved.local_metadata, SyncStatus.LOCAL_ONLY),
            "created_at": now,
            "updated_at": now,
        }

        await service.repository.upsert_entry(entry)

        # Agent-activity highlight for the ARIEL panel, emitted the moment the
        # entry is persisted and before attachments are processed — an
        # attachment failure must not lose the signal for an entry that already
        # exists. Passive on purpose: unlike the draft branch above, a direct
        # write does not steal focus. notify_agent_activity_async never raises; the
        # blocking call runs off the event loop.
        await notify_agent_activity_async("entry_create", "panel", panel="ariel", detail=entry_id)

        # Process attachments if provided
        attachment_count = 0
        if files:
            from osprey.services.ariel_search.attachments import (
                process_attachments_for_entry,
                with_screen_records,
            )

            attachment_infos = await process_attachments_for_entry(
                entry_id=entry_id,
                files=files,
                repository=service.repository,
            )
            # Update entry's attachments JSONB
            entry["attachments"] = attachment_infos
            entry["metadata"] = with_screen_records(entry["metadata"], files, attachment_infos)
            await service.repository.upsert_entry(entry)
            attachment_count = len(attachment_infos)

        return json.dumps(
            {
                "entry_id": entry_id,
                "message": f"Entry {entry_id} created successfully",
                "source_system": ARIEL_NATIVE_SOURCE_SYSTEM,
                "attachment_count": attachment_count,
            },
            default=str,
        )

    except EntryFieldError as exc:
        return _entry_field_refusal(exc, descriptors)
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("entry_create failed")
        return make_error(
            "internal_error",
            f"Failed to create entry: {exc}",
            ["Check ARIEL database connectivity."],
        )
