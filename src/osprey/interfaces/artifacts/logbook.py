"""Logbook Entry Composer — compose and submit ARIEL logbook entries from the gallery.

Gathers metadata about artifacts/context entries + the session audit trail,
calls the configured composition model to write a narrative logbook entry,
then submits as an ARIEL draft for human review in the ARIEL web form.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from osprey.mcp_server.session import gather_session_metadata
from osprey_connectors.workspace import resolve_shared_data_root

logger = logging.getLogger("osprey.interfaces.artifacts.logbook")

logbook_router = APIRouter(prefix="/api/logbook")

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class AssembleRequest(BaseModel):
    purpose: str = "general"
    detail_level: str = "standard"
    nudge: str | None = None


class AssembleResponse(BaseModel):
    prompt: str


class ComposeRequest(BaseModel):
    artifact_id: str | None = None
    purpose: str | None = None
    detail_level: str | None = None
    nudge: str | None = None
    custom_prompt: str | None = None
    # Context controls
    include_session_log: bool = True
    artifact_ids: list[str] | None = None  # overrides artifact_id when provided
    # Model selection
    model: str | None = None  # a model id the composition provider serves


class ComposeResponse(BaseModel):
    subject: str
    details: str
    tags: list[str]
    artifact_ids: list[str]


class SubmitRequest(BaseModel):
    subject: str
    details: str
    author: str | None = None
    logbook: str | None = None
    shift: str | None = None
    tags: list[str] | None = None
    artifact_ids: list[str] | None = None


class SubmitResponse(BaseModel):
    draft_id: str
    url: str
    message: str


# ---------------------------------------------------------------------------
# Context gathering
# ---------------------------------------------------------------------------


@dataclass
class ComposedContext:
    artifact_meta: dict[str, Any] | None
    artifacts_meta: list[dict[str, Any]]  # multi-artifact support
    audit_trail: list[dict[str, Any]]
    chat_history: list[dict[str, Any]]
    #: How much of the session the agent record answered: ``complete``,
    #: ``incomplete`` or ``unavailable``; ``""`` when the session was not read.
    record: str = ""
    record_reason: str = ""


async def gather_context(
    artifact_id: str | None,
    artifact_store: Any,
    project_dir: Path,
    *,
    artifact_ids: list[str] | None = None,
    include_session_log: bool = True,
) -> ComposedContext:
    """Gather metadata from the artifact store and the session's agent record.

    If *artifact_ids* is provided, those artifacts are loaded (multi-artifact
    mode) and *artifact_id* is ignored.  If *include_session_log* is False
    the session is not read at all. The session is the one this process
    serves, else the newest transcript of *project_dir*.
    """
    artifact_meta: dict[str, Any] | None = None
    artifacts_meta: list[dict[str, Any]] = []

    if artifact_ids is not None:
        # Multi-artifact mode
        for aid in artifact_ids:
            entry = artifact_store.get_entry(aid)
            if entry is not None:
                artifacts_meta.append(entry.to_dict())
        # Single-artifact callers read artifact_meta; give them the first
        if artifacts_meta:
            artifact_meta = artifacts_meta[0]
    elif artifact_id is not None:
        entry = artifact_store.get_entry(artifact_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Artifact {artifact_id} not found")
        artifact_meta = entry.to_dict()
        artifacts_meta = [artifact_meta]

    # Read the session's audit trail and conversation from the agent record
    audit_trail: list[dict[str, Any]] = []
    chat_history: list[dict[str, Any]] = []
    record = ""
    record_reason = ""
    if include_session_log:
        try:
            from osprey.mcp_server import session as session_record

            session_id = session_record.current_session_id(project_dir)
            if session_id:
                read = await asyncio.to_thread(session_record.read_timeline, session_id)
                events = session_record.session_events(read.nodes, session_id)
                audit_trail = events[-20:]
                chat_history = session_record.chat_history(read.nodes)
                record, record_reason = read.record, read.reason
            else:
                record = session_record.RECORD_COMPLETE
        except Exception as exc:
            logger.warning("Could not read the session from the agent record", exc_info=True)
            record, record_reason = "unavailable", str(exc)

    return ComposedContext(
        artifact_meta=artifact_meta,
        artifacts_meta=artifacts_meta,
        audit_trail=audit_trail,
        chat_history=chat_history,
        record=record,
        record_reason=record_reason,
    )


# ---------------------------------------------------------------------------
# Prompt templates & assembly
# ---------------------------------------------------------------------------

JSON_FORMAT_INSTRUCTIONS = (
    "Respond with a JSON object containing exactly these fields:\n"
    '- "subject": a short title (max 120 chars)\n'
    '- "details": the narrative body (1-3 paragraphs, plain text)\n'
    '- "tags": a list of 2-5 relevant tags (lowercase, no spaces)'
)

#: The opening sentence of both prompts. It names no domain: the deployment's
#: facility sentence follows it (:func:`with_facility`).
_ROLE = "You are a logbook entry composer for a control room."

# Fixed prompt, used when no steering fields are provided
SYSTEM_PROMPT = (
    f"{_ROLE} "
    "Write concise, technical logbook entries suitable for operator shift logs.\n\n"
    "STRICT RULES:\n"
    "- State ONLY what was done and what the data shows. Never interpret intent.\n"
    "- Never speculate about WHY something was done or what it might mean.\n"
    "- Never claim to see trends, anomalies, drift, or stability unless the "
    "data explicitly quantifies them.\n"
    "- If you cannot verify a claim from the provided data, do not make it.\n\n"
    + JSON_FORMAT_INSTRUCTIONS
)

BASE_PREAMBLE = (
    f"{_ROLE} "
    "Write clean, technical entries suitable for operator shift logs.\n\n"
    "STRICT RULES — violations make the entry useless:\n"
    "- State ONLY verifiable facts: what was requested, what tools were called, "
    "what data was produced. Never infer operator intent or motivation.\n"
    "- Do NOT interpret results. Do not say data looks 'stable', 'nominal', "
    "'within tolerance', or 'anomalous' unless the operator explicitly said so.\n"
    "- Do NOT add analysis or conclusions. A plot was created — you do not know "
    "what the operator sees in it.\n"
    "- Describe the artifact (what it shows, what channels, what time range) "
    "without editorializing about what it means.\n"
    "- Use the conversation log to understand what was asked for, not to "
    "speculate about why."
)

PURPOSE_FRAGMENTS = {
    "observation": (
        "This is an OBSERVATION entry. Write ONLY what was done and what was "
        "produced. Example of correct tone: 'Created 3D scatter plot of BPM18, "
        "BPM19, BPM20 horizontal positions over 24h, color-coded by time.'\n"
        "Example of WRONG tone: 'Plot was generated to assess beam trajectory "
        "stability.' — you do not know the operator's intent.\n"
        "Example of WRONG tone: 'No anomalies observed.' — you cannot see the plot."
    ),
    "action_taken": (
        "This is an ACTION TAKEN entry. Record what action was performed and "
        "what the direct result was. State the action, the parameters used, and "
        "the outcome. Do not speculate about why the action was taken unless the "
        "operator explicitly stated the reason in the conversation."
    ),
    "anomaly": (
        "This is an ANOMALY entry. Describe the unexpected behavior using only "
        "facts from the conversation and data. State what was observed, what "
        "values were seen, and what the expected values were. Do not speculate "
        "about causes unless the operator identified them."
    ),
    "investigation": (
        "This is an INVESTIGATION entry. Record what was examined, what data "
        "was pulled, and what the operator found. Only state conclusions the "
        "operator explicitly reached in the conversation."
    ),
    "routine_check": (
        "This is a ROUTINE CHECK entry. List what was checked and the readings "
        "obtained. State values without characterizing them as normal or abnormal "
        "unless the operator said so."
    ),
    "general": (
        "Write a factual logbook entry based on the provided context. Describe "
        "what was done and what was produced. Do not add interpretation."
    ),
}

DETAIL_FRAGMENTS = {
    "brief": "Keep the entry to 1-2 sentences. Just the essential facts.",
    "standard": (
        "Write 1 short paragraph covering: what was requested, what data/artifacts "
        "were produced, and the key parameters (channels, time range, etc.)."
    ),
    "detailed": (
        "Write 2-3 paragraphs covering: the operator's request, the data sources "
        "and parameters used, and what artifacts were produced. Include specific "
        "channel names, time ranges, and numerical values from the data. Do not "
        "add interpretation beyond what the operator stated."
    ),
}


def with_facility(prompt: str, facility: str) -> str:
    """*prompt* with the *facility* sentence after its opening role sentence.

    Args:
        prompt: ``SYSTEM_PROMPT`` or ``BASE_PREAMBLE``.
        facility: The sentence of
            :func:`osprey.utils.facility.facility_sentence`; ``""`` changes
            nothing.
    """
    return prompt.replace(_ROLE, f"{_ROLE} {facility}", 1) if facility else prompt


def _read_facility_sentence(render_root: Path) -> str:
    """The facility sentence of the render at *render_root*, or ``""``.

    ``""`` for a render without an identity, and for one whose facility file
    cannot be read (:func:`osprey.utils.facility.facility_sentence` logs it):
    the entry is composed without the sentence. Blocking.
    """
    from osprey.utils.facility import facility_sentence
    from osprey_connectors.config import get_config_value

    try:
        project_name = get_config_value("project_name", None)
    except Exception:  # no loadable config: the facility file alone names it
        project_name = None
    return facility_sentence(render_root, project_name if isinstance(project_name, str) else None)


async def _facility_sentence(request: Request) -> str:
    """The deployment's facility sentence, read once per app."""
    state = request.app.state
    known = getattr(state, "logbook_facility_sentence", None)
    if isinstance(known, str):
        return known
    render_root = Path(getattr(state, "agent_project_dir", None) or Path.cwd())
    sentence = await asyncio.to_thread(_read_facility_sentence, render_root)
    state.logbook_facility_sentence = sentence
    return sentence


def assemble_prompt(
    purpose: str = "general",
    detail_level: str = "standard",
    nudge: str | None = None,
    facility: str = "",
) -> str:
    """Deterministically assemble a system prompt from steering selections.

    *facility* is the deployment's facility sentence; ``""`` adds none.
    """
    purpose_text = PURPOSE_FRAGMENTS.get(purpose, PURPOSE_FRAGMENTS["general"])
    detail_text = DETAIL_FRAGMENTS.get(detail_level, DETAIL_FRAGMENTS["standard"])

    parts = [
        with_facility(BASE_PREAMBLE, facility),
        purpose_text,
        detail_text,
        JSON_FORMAT_INSTRUCTIONS,
    ]
    if nudge and nudge.strip():
        parts.append(f"Additional operator guidance: {nudge.strip()}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# LLM composition
# ---------------------------------------------------------------------------


def _format_artifact_section(label: str, meta: dict[str, Any]) -> str:
    """Format a single artifact's metadata for the LLM prompt."""
    lines = [
        f"## {label}",
        f"Title: {meta.get('title', 'N/A')}",
        f"Type: {meta.get('artifact_type', 'N/A')}",
        f"Description: {meta.get('description', 'N/A')}",
        f"Created: {meta.get('timestamp', 'N/A')}",
    ]
    if meta.get("category"):
        lines.append(f"Category: {meta['category']}")
    if meta.get("summary"):
        lines.append(f"Summary: {json.dumps(meta['summary'], default=str)}")
    return "\n".join(lines)


def _build_user_prompt(ctx: ComposedContext) -> str:
    """Build the user prompt from gathered context."""
    sections: list[str] = []

    if ctx.artifacts_meta:
        for i, meta in enumerate(ctx.artifacts_meta):
            label = "Artifact" if len(ctx.artifacts_meta) == 1 else f"Artifact {i + 1}"
            sections.append(_format_artifact_section(label, meta))
    elif ctx.artifact_meta:
        sections.append(_format_artifact_section("Artifact", ctx.artifact_meta))

    if ctx.record in ("incomplete", "unavailable"):
        sections.append(
            f"## Session record\nThe session record is {ctx.record}"
            + (f" ({ctx.record_reason})" if ctx.record_reason else "")
            + "; the conversation and tool calls below may be missing steps."
        )

    if ctx.chat_history:
        chat_lines = []
        for turn in ctx.chat_history[-30:]:
            role = turn.get("role", "?").upper()
            ts = turn.get("timestamp", "")[:19]
            content = turn.get("content", "")
            chat_lines.append(f"[{ts}] {role}: {content}")
        sections.append("## Conversation log\n" + "\n\n".join(chat_lines))

    if ctx.audit_trail:
        trail_lines = []
        for evt in ctx.audit_trail[-10:]:
            tool = evt.get("tool", evt.get("type", "?"))
            ts = evt.get("timestamp", "")[:19]
            result = evt.get("result_summary", "")
            # Tool arguments are deliberately left out: they are the part of
            # a session most likely to carry values the operator did not mean
            # to publish, and this prompt leaves the deployment for an
            # external LLM provider (same policy as the feedback composer).
            line = f"  {ts} {tool}"
            if result:
                line += f" → {result[:200]}"
            trail_lines.append(line)
        sections.append("## Recent session activity\n" + "\n".join(trail_lines))

    return "\n\n".join(sections) or "No context available."


def _clean_llm_json(text: str) -> str:
    """Strip markdown code fences and preamble from an LLM JSON response."""
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    text = text.removesuffix("```")
    text = text.strip()

    if not text.startswith("{") and not text.startswith("["):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)

    return text


def _composition_provider() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """The composition provider's name, its ``api.providers`` entry, and ``logbook.composition``.

    The provider is ``logbook.composition.provider``, falling back to the
    project's ``claude_code.provider``. There is no built-in one: a wrong
    provider silently bills the wrong account.

    Raises:
        HTTPException: 503 when no provider is configured, the configured one
            is not a name, or the provider is absent from ``api.providers``.
    """
    from osprey.models.config import get_provider_config
    from osprey_connectors.config import get_config_value

    comp = get_config_value("logbook.composition", {})
    if not isinstance(comp, dict):
        comp = {}

    provider = comp.get("provider") or get_config_value("claude_code.provider", "")
    if not provider:
        raise HTTPException(
            status_code=503,
            detail=(
                "No provider configured for logbook composition. Set "
                "logbook.composition.provider in config.yml (it falls back to "
                "claude_code.provider) to a provider declared under api.providers."
            ),
        )
    if not isinstance(provider, str):
        raise HTTPException(
            status_code=503,
            detail=(
                "The logbook composition provider must be a provider name, got "
                f"{type(provider).__name__}. Check logbook.composition.provider and "
                "claude_code.provider in config.yml."
            ),
        )

    provider_cfg = get_provider_config(provider)
    if not provider_cfg:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Provider '{provider}' not found in api.providers. "
                "Check logbook.composition.provider in config.yml."
            ),
        )
    return provider, provider_cfg, comp


def _served_ids(provider_cfg: dict[str, Any]) -> list[str]:
    models = provider_cfg.get("models") or []
    return [str(m) for m in models] if isinstance(models, list) else []


def _default_composition_model(
    provider: str, provider_cfg: dict[str, Any], comp: dict[str, Any]
) -> str:
    """``logbook.composition.model``, else the deployment's main model.

    Raises:
        HTTPException: 503 when neither names a model.
    """
    from osprey.models.config import main_model_id
    from osprey_connectors.config import get_config_value

    if comp.get("model"):
        return str(comp["model"])
    config = {
        "claude_code": {
            "provider": get_config_value("claude_code.provider", None),
            "default_model": get_config_value("claude_code.default_model", None),
        },
        "api": {"providers": {provider: provider_cfg}},
    }
    try:
        return main_model_id(config, provider)
    except ValueError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"No model named for logbook composition on provider '{provider}'. Set "
                f"logbook.composition.model, claude_code.default_model, or "
                f"api.providers.{provider}.default_model in config.yml."
            ),
        ) from exc


def _resolve_composition_model(
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve provider and model_id for logbook composition.

    Resolution order:
    1. Provider: ``logbook.composition.provider``, falling back to the
       project's ``claude_code.provider``.
    2. Model id: *model* — the compose panel's choice — when given; it comes
       from a browser, so an id ``api.providers[provider].models`` does not list
       is refused. Otherwise ``logbook.composition.model``, else the
       deployment's main model (:func:`osprey.models.config.main_model_id`).

    Returns:
        (provider, model_id) tuple

    Raises:
        HTTPException: 400 when *model* is not an id the provider serves; 503
            when no provider is configured, the provider is absent from
            ``api.providers``, or no model is named anywhere.
    """
    provider, provider_cfg, comp = _composition_provider()

    if model:
        served = _served_ids(provider_cfg)
        if model not in served:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Provider '{provider}' does not serve '{model}'. It serves: "
                    f"{', '.join(served) or 'no listed models'}."
                ),
            )
        return provider, model

    return provider, _default_composition_model(provider, provider_cfg, comp)


async def compose_entry(
    ctx: ComposedContext,
    system_prompt: str | None = None,
    model: str | None = None,
    facility: str = "",
) -> ComposeResponse:
    """Call the configured LLM provider to compose a logbook entry.

    Uses ``aget_chat_completion()`` with provider + model_id resolved by
    :func:`_resolve_composition_model` from ``logbook.composition`` (or the
    project's ``claude_code.provider``) and the provider's served models.

    If *system_prompt* is provided it is used directly; otherwise the fixed
    ``SYSTEM_PROMPT`` is used, with the *facility* sentence when there is one.

    *model* is the compose panel's choice, a model id the provider serves.
    """
    from osprey.models.completion import aget_chat_completion
    from osprey.models.messages import ChatCompletionRequest, ChatMessage

    provider, model_id = _resolve_composition_model(model)

    effective_prompt = (
        system_prompt if system_prompt is not None else with_facility(SYSTEM_PROMPT, facility)
    )

    try:
        chat_request = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content=effective_prompt),
                ChatMessage(role="user", content=_build_user_prompt(ctx)),
            ]
        )

        text = await aget_chat_completion(
            chat_request=chat_request,
            provider=provider,
            model_id=model_id,
        )

        raw = str(text).strip()
        raw = _clean_llm_json(raw)
        parsed = json.loads(raw)

        artifact_ids: list[str] = []
        for meta in ctx.artifacts_meta:
            aid = meta.get("id")
            if aid:
                artifact_ids.append(aid)

        return ComposeResponse(
            subject=parsed.get("subject", "Untitled entry"),
            details=parsed.get("details", ""),
            tags=parsed.get("tags", []),
            artifact_ids=artifact_ids,
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=503, detail=f"LLM returned invalid JSON: {exc}") from exc
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"LLM provider error: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LLM API error: {exc}") from exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


class ServedModel(BaseModel):
    id: str
    name: str


class ModelsResponse(BaseModel):
    provider: str
    default: str
    models: list[ServedModel]


@logbook_router.get("/models", response_model=ModelsResponse)
async def models_endpoint():
    """The models the compose panel offers: what the composition provider serves."""
    from osprey.models.display import display_model_name

    provider, provider_cfg, comp = _composition_provider()
    default = _default_composition_model(provider, provider_cfg, comp)
    ids = _served_ids(provider_cfg)
    if default not in ids:
        ids = [default, *ids]
    return ModelsResponse(
        provider=provider,
        default=default,
        models=[ServedModel(id=model_id, name=display_model_name(model_id)) for model_id in ids],
    )


@logbook_router.post("/assemble-prompt", response_model=AssembleResponse)
async def assemble_prompt_endpoint(req: AssembleRequest, request: Request):
    """Assemble a system prompt from steering selections (no LLM call)."""
    return AssembleResponse(
        prompt=assemble_prompt(
            purpose=req.purpose,
            detail_level=req.detail_level,
            nudge=req.nudge,
            facility=await _facility_sentence(request),
        )
    )


@logbook_router.post("/compose", response_model=ComposeResponse)
async def compose(req: ComposeRequest, request: Request):
    """Gather context and compose a logbook entry draft via LLM."""
    # artifact_ids overrides artifact_id; at least one source required
    if not req.artifact_ids and not req.artifact_id:
        raise HTTPException(
            status_code=422,
            detail="At least one of artifact_id or artifact_ids is required",
        )

    store = request.app.state.artifact_store
    # Resolved at app creation (see `create_app`), not per request.
    project_dir = Path(getattr(request.app.state, "agent_project_dir", None) or Path.cwd())

    # Resolve "all" sentinel → load every artifact from store
    effective_artifact_ids = req.artifact_ids
    if effective_artifact_ids == ["all"]:
        effective_artifact_ids = [e.id for e in store.list_entries()]

    ctx = await gather_context(
        artifact_id=req.artifact_id,
        artifact_store=store,
        project_dir=project_dir,
        artifact_ids=effective_artifact_ids,
        include_session_log=req.include_session_log,
    )

    # Resolve system prompt: custom_prompt > steering fields > fixed default
    facility = await _facility_sentence(request)
    system_prompt: str | None = None
    if req.custom_prompt:
        system_prompt = req.custom_prompt
    elif req.purpose or req.detail_level:
        system_prompt = assemble_prompt(
            purpose=req.purpose or "general",
            detail_level=req.detail_level or "standard",
            nudge=req.nudge,
            facility=facility,
        )

    return await compose_entry(ctx, system_prompt=system_prompt, model=req.model, facility=facility)


@logbook_router.post("/submit", response_model=SubmitResponse)
async def submit(req: SubmitRequest):
    """Submit the composed entry as an ARIEL draft."""
    try:
        draft_id = f"draft-{uuid.uuid4().hex[:12]}"
        drafts_dir = resolve_shared_data_root() / "drafts"
        drafts_dir.mkdir(parents=True, exist_ok=True)

        draft_data: dict[str, Any] = {
            "draft_id": draft_id,
            "subject": req.subject.strip(),
            "details": req.details.strip(),
            "author": req.author,
            "logbook": req.logbook,
            "shift": req.shift,
            "tags": req.tags or [],
            "metadata": {
                "session_metadata": gather_session_metadata("gallery-compose"),
            },
        }

        # Create metadata.json attachment (belt-and-suspenders persistence)
        metadata_json = json.dumps(draft_data["metadata"], indent=2)
        meta_file = drafts_dir / f"{draft_id}-metadata.json"
        meta_file.write_text(metadata_json)
        draft_data["attachment_paths"] = [str(meta_file)]

        # Resolve artifact attachments if provided
        if req.artifact_ids:
            from osprey.mcp_server.export.converter import PlaywrightNotInstalledError

            try:
                from osprey.agent_runner.artifact_resolve import resolve_artifact_paths

                artifact_paths = await resolve_artifact_paths(req.artifact_ids)
                draft_data["attachment_paths"].extend(artifact_paths)
            except PlaywrightNotInstalledError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Failed to resolve artifacts: {exc}"
                ) from exc

        filepath = drafts_dir / f"{draft_id}.json"
        filepath.write_text(json.dumps(draft_data, indent=2))

        # Default to the web terminal's origin-relative proxy path (see the
        # matching note in mcp_server/ariel/tools/entry.py): the panel embeds at
        # /panel/ariel and resolves this with `new URL(url, origin)`, so a
        # relative path loads through the proxy. An absolute container-internal
        # address (127.0.0.1:10300 — the ariel slot at the default port base) is
        # unreachable from the user's browser. Set ARIEL_WEB_URL for standalone
        # (non-proxied) ARIEL deployments.
        base_url = os.environ.get("ARIEL_WEB_URL", "/panel/ariel")
        url = f"{base_url}/#create?draft={draft_id}"

        # No panel_focus broadcast here. Composing a logbook entry is a HUMAN
        # gesture in the gallery, and notify_panel_focus is an agent-source,
        # all-clients channel: it painted agent styling on every connected
        # browser and yanked every operator's workspace to ARIEL because one
        # person clicked Submit. Navigation is now sender-local — the gallery
        # page posts `osprey:navigate` to its host window (see the submit
        # success path in static/js/logbook.js and the host listener in
        # web_terminal/static/js/app.js), so only the client that gestured
        # moves, with no agent attribution. A standalone (non-embedded)
        # gallery has no host to notify and keeps the returned URL as its
        # only affordance.
        return SubmitResponse(
            draft_id=draft_id,
            url=url,
            message=f"Draft {draft_id} created. Open the URL to review and submit: {url}",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to create draft: {exc}") from exc
