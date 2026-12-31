"""REST chat endpoint — send a prompt, get a response via SSE or buffered JSON.

POST /api/chat?stream={true|false}
Body: {"prompt": "...", "chat_id": "..."}
A prompt that opens with a slash command the chat does not list is refused
with 400 ``command_not_available``, before any turn opens.

POST /api/chat/{chat_id}/permission
Body: {"request_id": "...", "allow": bool, "answers"?: {...}, "message"?: "..."}
Answers a ``permission_request`` frame the in-flight turn is waiting on.

GET /api/chat/{chat_id}/events
A live SSE feed of every frame the chat's agent emits, opening with a ``hello``
snapshot; how reloaded and second tabs follow a running turn.

GET /api/chat/commands
Answers {"commands": [{"name", "description", "argument_hint", "kind"}, ...]},
the slash commands the chat agent accepts in this project.

The operator chat is keyed on a caller-supplied ``chat_id`` and backed by a
registry-managed :class:`OperatorSession` (the ``ChatSessionPool``). Each POST
mints a per-session turn guard, then consumes one
:meth:`OperatorSession.run_turn` — the turn machine (queue consumption,
silence deadline, heartbeats, terminal detection, quiesce/release) lives
there; the two branches here only map its output to SSE frames or a buffered
JSON payload.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from osprey.agent_runner import HAS_SDK, AgentRunError
from osprey.audit.envelope import POSTURE_SOURCE_PROCESS
from osprey.interfaces.web_terminal import chat_queue_store, session_meta, transcript_map
from osprey.interfaces.web_terminal.chat_session_pool import ChatSessionTerminatedError
from osprey.interfaces.web_terminal.operator_session import (
    POSTURE_SOURCE_LIVE,
    QUEUE_HELD,
    OperatorSession,
    PromptStoppedError,
    TurnEndedError,
    TurnInProgressError,
    TurnSilenceTimeout,
    build_operator_child_env,
    chat_models,
    default_chat_model,
    is_terminal_event,
    mark_turn_end,
)
from osprey.interfaces.web_terminal.routes.chat_attachments import mark_sent
from osprey.interfaces.web_terminal.session_handoff import (
    SURFACE_CHAT,
    ChannelClosed,
    HandoffError,
    HandoffRefused,
    SpawnRequest,
    acquire_surface,
)
from osprey.interfaces.web_terminal.session_key import is_posture_key
from osprey.interfaces.web_terminal.slash_commands import (
    list_chat_slash_commands,
    unavailable_command,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Default turn timeout (SDK silence) when app.state.chat_turn_timeout_s is unset.
_DEFAULT_TURN_TIMEOUT_S = 600
# Cadence of `: heartbeat` SSE comment frames emitted while awaiting SDK events.
HEARTBEAT_INTERVAL_S = 15
#: The header of a 204 from the chat's event feed: the model that will answer
#: the chat's first prompt. Omitted when the deployment's model cannot be resolved.
CHAT_MODEL_HEADER = "X-Osprey-Chat-Model"


class ChatRequest(BaseModel):
    """Body of ``POST /api/chat``.

    ``chat_id`` is deliberately unconstrained. It is the caller's own pool key
    — any client that wants a private conversation picks one and keeps using
    it — and narrowing it here would break every embedder that keys chats on
    something of its own while buying nothing: the id never leaves the pool's
    in-memory dict on this path.

    The closed bare-UUID grammar lives on the *posture* surface instead
    (:mod:`osprey.interfaces.web_terminal.session_key`), because that is
    where a caller-supplied key becomes a store key on disk that decides a
    child's execution mode. The practical consequence is worth stating: the
    shipped client mints its chat id with ``crypto.randomUUID()``
    (``static/js/chat.js``), so its chats are addressable by the posture route,
    while a chat id of some other shape still chats perfectly well and simply
    cannot have a posture set on it. Such a child is spawned — and audited —
    as ``posture_source=process`` rather than ``live``, because ``live`` means
    "a store keeps answering for this key" and for an unaddressable id no
    store ever will (see :func:`_acquire_chat_turn`).
    """

    prompt: str
    chat_id: str
    #: Queue the prompt behind the running turn, or refuse it: never start a turn.
    queue_only: bool = False


class InterruptRequest(BaseModel):
    """Body of ``POST /api/chat/{chat_id}/interrupt``; optional.

    ``send_queued`` leaves the queued messages with the agent, which answers
    them once the interrupted turn has ended. Without it they are held back.
    ``turn`` names the turn to stop by the ``seq`` of its ``turn_start`` frame
    (``turn`` in the feed's ``hello``), so a stop that arrives late does not
    reach the turn after it. Without it whatever runs is stopped, and so is
    every prompt this server has received whose turn has not started.
    """

    send_queued: bool = False
    turn: int | None = None


class _TurnRunning(Exception):
    """The chat's agent is in a turn: the prompt joins the queue behind it."""

    def __init__(self, session: OperatorSession) -> None:
        super().__init__("a turn is running for this chat")
        self.session = session


@dataclass(eq=False)
class _PromptStart:
    """A prompt this server has received and no session holds yet.

    It keeps the stop that arrives before there is a session to take it. It is
    also the channel its hand-off waits on, which a stop closes.
    """

    request: Request
    stopped: bool = False

    async def is_closed(self) -> bool:
        return self.stopped or await self.request.is_disconnected()


def _prompt_starts(request: Request) -> dict[str, list[_PromptStart]]:
    """The prompts on their way to a session, by chat id."""
    state = request.app.state
    if not hasattr(state, "chat_prompt_starts"):
        state.chat_prompt_starts = {}
    return cast("dict[str, list[_PromptStart]]", state.chat_prompt_starts)


@contextmanager
def _prompt_start(request: Request, chat_id: str) -> Iterator[_PromptStart]:
    """List a prompt of *chat_id* as on its way for the length of the block."""
    starts = _prompt_starts(request)
    start = _PromptStart(request)
    starts.setdefault(chat_id, []).append(start)
    try:
        yield start
    finally:
        starts[chat_id].remove(start)
        if not starts[chat_id]:
            del starts[chat_id]


class ModelChoice(BaseModel):
    """Body of ``POST /api/chat/{chat_id}/model``: one of ``GET /api/chat/models``."""

    model: str


#: How many chats with no agent yet can hold a model choice. The ids are the
#: client's own, so the oldest choice goes when a new one would pass this.
_PENDING_MODELS_MAX = 256


class PermissionAnswer(BaseModel):
    """Body of ``POST /api/chat/{chat_id}/permission``.

    ``answers`` (question text -> chosen label, several labels comma-joined)
    answers an ``AskUserQuestion``; for a tool approval it is omitted.
    ``for_session`` allows the tool for the rest of the session, where the
    request offered that (``can_allow_session``).
    """

    request_id: str
    allow: bool
    answers: dict[str, str] | None = None
    message: str | None = None
    for_session: bool = False


#: Longest string value of a tool input the chat client is sent. Inputs are
#: shown as a one-line summary and an expandable detail, never edited.
_INPUT_VALUE_CHARS = 2000
#: Deepest nesting of a tool input the chat client is sent. A container nested
#: deeper is replaced by a marker, so an input built to be bottomless cannot end
#: the stream that carries it.
_INPUT_DEPTH = 8


def clip_input(value: Any, depth: int = 0) -> Any:
    """Return *value* with every string inside it cut to ``_INPUT_VALUE_CHARS``
    and every container below ``_INPUT_DEPTH`` replaced by a marker.

    The live stream and the replay (``routes/session.py``) clip through this one
    function, so a reloaded chat shows the inputs the live chat did.
    """
    if isinstance(value, str):
        return value if len(value) <= _INPUT_VALUE_CHARS else value[:_INPUT_VALUE_CHARS] + "…"
    if isinstance(value, dict):
        if depth >= _INPUT_DEPTH:
            return "{…}"
        return {k: clip_input(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        if depth >= _INPUT_DEPTH:
            return "[…]"
        return [clip_input(v, depth + 1) for v in value]
    return value


#: The fields the chat client receives, per frame type the wire reduces: what
#: the chat renders and nothing else. ``seq`` rides every frame (the follower
#: notices a gap by it). A ``system`` frame keeps what ``chat-system.js`` and
#: the model tag (``model`` on init) read, so the child's conversation id
#: (``session_id`` on init) reaches the chat on no frame; the browser learns it
#: only from the hand-off door. Cost and turn counts on ``result``, and the
#: breakdowns of a ``context`` reading, are never sent.
_CHAT_FRAME_FIELDS: dict[str, frozenset[str]] = {
    "result": frozenset({"type", "seq", "is_error", "duration_ms"}),
    "context": frozenset({"type", "seq", "used_tokens", "window_tokens", "percent"}),
    "system": frozenset(
        {
            "type",
            "seq",
            "subtype",
            # init
            "model",
            # agent_done
            "tool_use_id",
            "status",
            "summary",
            # compact_boundary
            "trigger",
            "pre_tokens",
            # api_retry
            "attempt",
            "max_retries",
            "error_status",
        }
    ),
}


def _strip_for_chat(event: dict[str, Any]) -> dict[str, Any]:
    """Return a wire-hygiene copy of *event* for the chat API client.

    The chat renders tool chips, thinking traces and approval cards, so the
    payloads those need pass through, bounded:

    - ``tool_use`` / ``permission_request``  ``input`` with long strings clipped.
    - ``tool_result``  only the clipped ``preview`` the stream already carries.
    - ``result`` / ``context`` / ``system``  reduced to the fields
      ``_CHAT_FRAME_FIELDS`` declares for the type.
    - every other type (``text``, ``thinking``, ``error``, ``session_reset``,
      the ``watchdog_*`` change notices, …) passes through unchanged.

    A frame that ends the turn leaves marked ``ends_turn: true``
    (:func:`mark_turn_end`); no other frame carries the field.

    The input event is never mutated; a new dict is returned whenever a change
    applies (and the same object may be returned for pass-through types).
    """
    return mark_turn_end(_bounded(event))


def _bounded(event: dict[str, Any]) -> dict[str, Any]:
    """Return *event* with its payloads bounded as :func:`_strip_for_chat` describes."""
    etype = event.get("type")

    if etype in ("tool_use", "permission_request") and "input" in event:
        return {**event, "input": clip_input(event["input"])}
    if etype == "tool_result":
        return {k: v for k, v in event.items() if k != "content"}
    allowed = _CHAT_FRAME_FIELDS.get(etype) if isinstance(etype, str) else None
    if allowed is not None:
        return {k: v for k, v in event.items() if k in allowed}

    return event


def _turn_timeout_s(request: Request) -> float:
    """Resolve the per-turn SDK-silence timeout from app.state (with default)."""
    return getattr(request.app.state, "chat_turn_timeout_s", _DEFAULT_TURN_TIMEOUT_S)


async def _acquire_chat_turn(
    request: Request, chat_id: str, start: _PromptStart
) -> tuple[OperatorSession, int, bool]:
    """Take the session key for the chat, then mint this turn's guard.

    Every turn goes through :func:`acquire_surface`, because the key may be
    held by the terminal and only the hand-off door can stand
    that process down before this one starts. A key the chat already holds
    passes straight through: the pooled child is handed back and the spawn
    callback below is never called, so the pool's own environment comparison
    no longer runs per turn. It runs on the one path that still creates a
    child — this key holding nothing live.

    Returns ``(session, token, fresh_conversation)``. ``fresh_conversation``
    is True only when the child that will answer this prompt was started with
    no transcript to resume: the conversation begins here and the client is
    told so with a ``session_reset`` marker. A resumed child continues a
    conversation the operator has already seen — in the other surface, or in this
    one before a restart — so it carries no marker.

    Maps every failure to the HTTP contract with a machine-readable ``error``
    in the body: 409 when another surface or connection is consuming the key,
    when a terminal turn can only be ended by an interrupt
    (``handoff_needs_interrupt`` — the client offers to stop it and ask
    again), or when the chat was torn down as it started
    (:class:`ChatSessionTerminatedError`); 429 when the chat pool is full; 503
    when the hand-off's premise vanished under it. :class:`ChannelClosed` is
    left to the caller — the client that asked for this turn is already gone.

    Raises:
        _TurnRunning: When a turn is already in flight; the caller queues the
            prompt behind it.
        PromptStoppedError: When a stop reached *start* before the turn was
            taken. From then on the session keeps a stop of this prompt.
    """
    cwd: str = request.app.state.project_cwd
    registry = request.app.state.operator_registry

    async def spawn(spawn_request: SpawnRequest) -> OperatorSession:
        """Start the chat child the hand-off door asked for, under its key."""
        session, _created = await registry.get_or_create_chat_session(
            spawn_request.key,
            cwd,
            # A BUILDER, not a mapping — and that is load-bearing, not style.
            # The chat pool is keyed on chat_id, so that is this surface's
            # session identity and the key its runtime posture hangs on.
            #
            # The source is "live" only for a chat_id the posture surface can
            # actually address. chat_id is deliberately unconstrained here
            # (see ChatRequest), while the posture routes refuse anything
            # outside the closed bare-UUID grammar with a 400 — so for an
            # embedder-chosen key like "user-42-chat-3" no store will ever
            # answer, and stamping "live" would tell an auditor that a runtime
            # toggle governed a process no toggle can reach. "process" is the
            # honest word for that child: nothing established its posture but
            # the environment it inherited. The shipped client mints its id
            # with crypto.randomUUID(), so it always takes the "live" arm.
            #
            # Reading the store HERE and passing the result down would leave
            # the read and the pool's registration of this creation separated
            # by everything on the way in. Nothing today suspends in that gap,
            # but any awaited work added to this handler (an audit emitter, an
            # identity lookup) would let a concurrent POST /api/terminal/posture
            # land inside it: the flip writes the store, terminates a pool that
            # is still empty, answers 200 — and this creation then registers a
            # child carrying the posture the operator just left. The pool calls
            # the builder inside the lock hold that registers the pending
            # creation, so the flip must land wholly before it (fresh env) or
            # wholly after (superseded creation, 409). See
            # ``ChatSessionPool.get_or_create``.
            lambda: build_operator_child_env(
                cwd,
                session_key=spawn_request.key,
                app=request.app,
                posture_source=(
                    POSTURE_SOURCE_LIVE
                    if is_posture_key(spawn_request.key)
                    else POSTURE_SOURCE_PROCESS
                ),
                headers=request.headers,
            ),
            resume_id=spawn_request.resume_id,
        )
        return cast("OperatorSession", session)

    try:
        result = await acquire_surface(
            request.app,
            chat_id,
            SURFACE_CHAT,
            start,
            spawn=spawn,
        )
    except HandoffRefused as refused:
        # 409 for a contested key, 429 for a full pool, 503 for an outgoing
        # process that outlived its kill. The slug is what the client branches
        # on; the message is for the log and the developer console.
        raise HTTPException(
            status_code=refused.status,
            detail={"error": refused.error, "message": str(refused)},
        ) from None
    except HandoffError as failed:
        raise HTTPException(
            status_code=503,
            detail={"error": failed.error, "message": str(failed)},
        ) from None
    except ChatSessionTerminatedError:
        # The chat was torn down while this very session was starting — a
        # posture flip or an explicit DELETE. Retrying is the whole remedy and
        # it respawns under whatever the store now holds, so say so rather than
        # letting a deliberate teardown surface as a 500.
        raise HTTPException(
            status_code=409,
            detail={
                "error": "chat_terminated",
                "message": (
                    "This chat was terminated while it was starting; send the prompt again."
                ),
            },
        ) from None

    session = cast("OperatorSession", result.session)
    try:
        token = session.acquire_turn()
    except TurnInProgressError:
        # A turn started between the hand-off's own wait ending and this guard
        # being taken.
        raise _TurnRunning(session) from None
    if start.stopped:
        session.release_turn(token)
        raise PromptStoppedError("the prompt was stopped while its agent was starting")

    pending = _pending_models(request).pop(chat_id, None)
    if pending is not None and pending != session.model:
        # Chosen before the chat had an agent: it answers from this first prompt.
        try:
            await session.set_model(pending, turn_token=token)
        except Exception:
            session.release_turn(token)
            logger.warning("Could not switch chat %s to %s", chat_id, pending, exc_info=True)
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "model_switch_failed",
                    "message": f"The agent could not switch to {pending}.",
                },
            ) from None

    return session, token, result.spawned and result.resume_id is None


@router.post("/api/chat")
async def chat(request: Request, body: ChatRequest, stream: bool = True):
    """Send a prompt to Claude and receive the response.

    While the chat's agent is in a turn the prompt is queued behind it instead:
    the answer is 202 with ``{"queued": {"id", "text", "state"}}`` and no
    stream, and the queue goes out to every feed. The agent takes a queued
    prompt in after its running tool calls (see
    :meth:`OperatorSession.enqueue`). A slash command is not queued: 409
    ``command_needs_idle``. With ``queue_only`` a prompt that finds no turn
    running is refused, 409 ``no_turn_running``, rather than starting one.

    A prompt that is stopped before the agent has it never reaches the agent:
    the answer is 204, or a stream that closes with no turn in it. One that was
    to be queued is held in the queue instead. A client that goes away is not a
    stop: once the agent has the prompt, its turn runs on.

    Query params:
        stream  If true (default), return an SSE event stream.
                If false, buffer the full response and return JSON.
    """
    if not HAS_SDK:
        raise HTTPException(status_code=503, detail="Claude Agent SDK is not available")

    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="Prompt must not be empty")

    # Listed before the first await, so a stop finds the prompt from here on.
    with _prompt_start(request, body.chat_id) as start:
        # A command the chat does not list (``/login``, ``/model``, ``/config``) the
        # CLI would run itself. Refused here, before the key is taken or a turn
        # opens, so no client reaches it. The name goes back for the notice to say.
        # The project's command files are read off the loop.
        command = await asyncio.to_thread(
            unavailable_command, prompt, Path(request.app.state.project_cwd)
        )
        if command is not None:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "command_not_available",
                    "command": command,
                    "message": f"/{command} is not available in this chat.",
                },
            )

        live = request.app.state.operator_registry.get_chat_session(body.chat_id)
        if live is not None and live.is_active and (live.in_flight or live.turn_running):
            return await _queue_prompt(request, body.chat_id, live, prompt, held=start.stopped)
        if body.queue_only:
            raise HTTPException(
                status_code=409,
                detail={"error": "no_turn_running", "message": "No turn is running for this chat."},
            )

        try:
            session, token, fresh_conversation = await _acquire_chat_turn(
                request, body.chat_id, start
            )
        except _TurnRunning as running:
            return await _queue_prompt(
                request, body.chat_id, running.session, prompt, held=start.stopped
            )
        except (ChannelClosed, PromptStoppedError):
            # The client hung up while the session key was being handed over, or
            # the prompt was stopped. Nothing is left holding anything.
            return Response(status_code=204)
    # The prompt is accepted: the files it carries are the conversation's now,
    # and each new one is an artifact of this chat. File and index I/O, so off
    # the loop. The ids go to the turn-end record.
    upload_ids = await asyncio.to_thread(mark_sent, request.app, body.chat_id, prompt)

    turn_timeout_s = _turn_timeout_s(request)

    def follow_transcript() -> None:
        _record_transcript(request.app, body.chat_id, session, upload_ids)

    if not stream:
        return await _buffered_response(
            session,
            token,
            prompt,
            fresh_conversation,
            turn_timeout_s,
            on_turn_end=follow_transcript,
        )

    return StreamingResponse(
        _stream_events(
            session,
            token,
            prompt,
            fresh_conversation,
            turn_timeout_s,
            on_turn_end=follow_transcript,
        ),
        media_type="text/event-stream",
    )


async def _queue_prompt(
    request: Request, chat_id: str, session: OperatorSession, prompt: str, *, held: bool
) -> JSONResponse:
    """Queue *prompt* behind the turn *session* is in; the 202 names the queued entry.

    With *held*, a stop came first: the prompt is held back from the agent, as
    the stop holds back what was in the queue before it.

    A slash command is refused: what it does depends on the state the turn
    leaves, and the CLI runs a command between turns only.
    """
    if prompt.startswith("/"):
        raise HTTPException(
            status_code=409,
            detail={
                "error": "command_needs_idle",
                "message": "A slash command runs between turns, not while the agent works.",
            },
        )
    try:
        item = await session.enqueue(prompt, held=held)
    except RuntimeError:
        # The agent ended between the busy check and the hand-over.
        raise HTTPException(
            status_code=409,
            detail={
                "error": "chat_terminated",
                "message": "This chat's agent ended; send the prompt again.",
            },
        ) from None
    # Accepted: the files it carries are the conversation's, as for a sent prompt.
    upload_ids = await asyncio.to_thread(mark_sent, request.app, chat_id, prompt)
    _record_transcript(request.app, chat_id, session, upload_ids)
    return JSONResponse(content={"queued": item}, status_code=202)


def _record_transcript(
    app,
    key: str,
    session: OperatorSession,
    upload_ids: Mapping[str, str] | None = None,
) -> None:
    """Point *key* at the transcript its live child is on, once a turn has run.

    *upload_ids* are the artifacts :func:`mark_sent` saved for this turn's
    uploads, by stored name.

    The terminal's child reports every turn through the agent-turn hook,
    which writes the same map; the chat child runs with no such hook, so the
    route is where its transcript follows the key. Written after every turn,
    unconditionally, for the same reason the hook route writes
    unconditionally: a child that reports the key itself clears a stale
    pointer rather than keeping one to a conversation it has left. The map
    holds only canonical session UUIDs, so an embedder-chosen key or an id
    that is not one is left alone, as the hook route leaves them.

    The same move is appended to the session ledger (one ``session_transcript``
    frame when a row is written, none for a repeat), and the turn's uploads are
    stamped with ``metadata.transcript_id`` — the transcript the turn ended on,
    so an upload sent with a ``/clear`` belongs to the conversation it started.
    A failed stamp is logged: the upload then falls back to the key's ledger
    history, never fails the turn.
    """
    transcript_id = session.transcript_id
    if not transcript_id or not is_posture_key(key) or not is_posture_key(transcript_id):
        return
    transcript_map.set(app, key, transcript_id)
    session_meta.record_transcript_move(app, key, transcript_id)
    if upload_ids:
        _stamp_uploads(app, upload_ids.values(), transcript_id)


def _stamp_uploads(app, artifact_ids, transcript_id: str) -> None:
    """Merge ``metadata.transcript_id`` into each upload artifact; failures are logged."""
    root = getattr(app.state, "panel_status_root", None)
    ids = [aid for aid in artifact_ids if aid]
    if root is None or not ids:
        return
    try:
        from osprey.stores.artifact_store import ArtifactStore

        store = ArtifactStore(workspace_root=Path(root), auto_launch=False)
        store.merge_entry_metadata({aid: {"transcript_id": transcript_id} for aid in ids})
    except Exception:
        logger.warning("Could not stamp the turn's uploads with their transcript", exc_info=True)


async def _stream_events(
    session: OperatorSession,
    token: int,
    prompt: str,
    fresh_conversation: bool,
    turn_timeout_s: float,
    *,
    on_turn_end: Callable[[], None] | None = None,
):
    """SSE consumer of :meth:`OperatorSession.run_turn` for one turn.

    The turn machine — queue consumption, silence deadline, heartbeat cadence,
    terminal detection, and the quiesce/release discipline — lives in
    ``run_turn``. This wrapper only maps its output to the SSE wire: heartbeat
    markers become comment frames, events are stripped via
    :func:`_strip_for_chat`, a silence timeout becomes an error frame. The
    ``finally`` safety net covers the one exit ``run_turn`` cannot: the outer
    generator being closed before ``run_turn`` ever started (both calls are
    synchronous, so the pair cannot be interleaved by another request).
    """
    try:
        if fresh_conversation:
            yield _sse(_strip_for_chat({"type": "session_reset"}))

        async for event in session.run_turn(
            prompt, token, timeout_s=turn_timeout_s, heartbeat_s=HEARTBEAT_INTERVAL_S
        ):
            if event.get("type") == "heartbeat":
                yield ": heartbeat\n\n"
                continue
            yield _sse(_strip_for_chat(event))
    except PromptStoppedError:
        pass  # No turn started, so no frame ends one: the stream closes.
    except TurnSilenceTimeout:
        yield _sse(_strip_for_chat(_timeout_event()))
    except asyncio.CancelledError:
        # Non-terminal: client disconnect / re-delivered cancellation. The turn
        # runs on as an orphan (see run_turn); re-raise so Starlette sees it.
        raise
    except Exception as exc:
        logger.exception("Chat stream error")
        error_type = exc.error_type if isinstance(exc, AgentRunError) else type(exc).__name__
        yield _sse(
            _strip_for_chat({"type": "error", "message": str(exc), "error_type": error_type})
        )
    finally:
        session.end_consumer(token)
        if on_turn_end is not None:
            on_turn_end()


def _error_text(event: dict[str, Any]) -> str | None:
    """The reason a terminal ``error`` frame gives, or ``None`` when it gives none.

    The frame's own message when it has one, else the error's type (an exception
    raised with no text still names its class). Never a placeholder: a reason the
    frame does not carry is left out, and the response says only that it failed.
    """
    for key in ("message", "error_type"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _timeout_event() -> dict[str, Any]:
    """The error event emitted when the SDK goes silent past the turn timeout."""
    return {
        "type": "error",
        "message": "Timeout waiting for response",
        "error_type": "TimeoutError",
    }


async def _buffered_response(
    session: OperatorSession,
    token: int,
    prompt: str,
    fresh_conversation: bool,
    turn_timeout_s: float,
    *,
    on_turn_end: Callable[[], None] | None = None,
) -> Response:
    """Run one turn to completion and return a single reduced JSON response.

    Consumes the same :meth:`OperatorSession.run_turn` machine as the SSE
    branch — heartbeat markers are skipped instead of forwarded, and a silence
    timeout maps to 504 instead of an error frame. A ``session_reset`` marker is
    prepended to ``events`` when the conversation starts with this turn, and
    ``_strip_for_chat`` applies to every event. The top-level payload is reduced to exactly
    ``{text, events, is_error, error?}`` — cost/duration/turn counts never
    reach the chat client.
    """
    events: list[dict[str, Any]] = []
    text_parts: list[str] = []
    is_error = False
    error_msg: str | None = None
    status_code = 200

    if fresh_conversation:
        events.append(_strip_for_chat({"type": "session_reset"}))

    try:
        async for event in session.run_turn(
            prompt, token, timeout_s=turn_timeout_s, heartbeat_s=HEARTBEAT_INTERVAL_S
        ):
            etype = event.get("type")
            if etype == "heartbeat":
                continue

            events.append(_strip_for_chat(event))
            if etype == "text":
                text_parts.append(event.get("content", ""))
            elif etype == "result":
                is_error = bool(event.get("is_error"))
            elif etype == "error" and is_terminal_event(event):
                is_error, error_msg, status_code = True, _error_text(event), 500
    except PromptStoppedError:
        return Response(status_code=204)
    except TurnSilenceTimeout:
        is_error, error_msg, status_code = True, "Timeout waiting for response", 504
    except asyncio.CancelledError:
        # Abandoned request — the turn runs on as an orphan (see run_turn);
        # re-raise so the server sees the cancellation.
        raise
    finally:
        # Safety net for the never-started case only (see _stream_events).
        session.end_consumer(token)
        if on_turn_end is not None:
            on_turn_end()

    payload: dict[str, Any] = {
        "text": "".join(text_parts),
        "events": events,
        "is_error": is_error,
    }
    if error_msg is not None:
        payload["error"] = error_msg
    return JSONResponse(content=payload, status_code=status_code)


@router.post("/api/chat/{chat_id}/interrupt", status_code=204)
async def interrupt_chat(
    chat_id: str, request: Request, body: InterruptRequest | None = None
) -> Response:
    """Signal-only interrupt of whatever the chat's agent is doing.

    Queued messages are held back, shown as not sent, unless the body asks for
    ``send_queued``: then the agent answers them once the turn has ended.

    A turn in flight, or a response the CLI started on its own — either can be
    stopped from any tab. It never releases the turn guard; the turn's owner
    (its consumer, or the pump for a turn whose tab went away) does that when
    the interrupt's result arrives.

    A prompt whose turn has not started is stopped by a request that names no
    turn: it is withheld from the agent, or interrupted as soon as the agent
    begins to answer it. A prompt received after the stop is not touched.

    204 when the agent took the interrupt, when the stop is kept for a prompt
    on its way, or when there was nothing to interrupt (idempotent): it says
    the stop was asked, never that the turn ended. 409 ``turn_ended`` when the
    turn to stop is over and another one runs. 502 ``interrupt_failed`` when
    the agent did not take the interrupt: the turn may still run.
    """
    body = body or InterruptRequest()
    if body.turn is None:
        for start in _prompt_starts(request).get(chat_id, ()):
            start.stopped = True
    registry = request.app.state.operator_registry
    session = registry.get_chat_session(chat_id)
    if session is not None:
        try:
            await session.interrupt(send_queued=body.send_queued, turn=body.turn)
        except TurnEndedError:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "turn_ended",
                    "message": "That turn has ended; the agent is on another one.",
                },
            ) from None
        except Exception:
            logger.warning("Chat %s did not take the interrupt", chat_id, exc_info=True)
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "interrupt_failed",
                    "message": "The agent did not take the stop; the turn may still run.",
                },
            ) from None
    return Response(status_code=204)


@router.get("/api/chat/{chat_id}/queue")
async def chat_queue(chat_id: str, request: Request) -> dict[str, Any]:
    """The chat's queued messages, oldest first.

    Each is ``{"id", "text", "state"}``: ``queued`` while it waits for the
    agent, ``held`` when the agent stopped or ended before taking it in. With
    no agent running the stored queue answers, all of it held, so a message
    that was never sent still shows after the agent or this server restarted.
    """
    session = request.app.state.operator_registry.get_chat_session(chat_id)
    if session is not None:
        return {"items": session.queued}
    stored = await asyncio.to_thread(chat_queue_store.read, chat_id)
    return {"items": [{**item, "state": QUEUE_HELD} for item in stored]}


@router.delete("/api/chat/{chat_id}/queue/{message_id}")
async def take_back_queued(chat_id: str, message_id: str, request: Request) -> dict[str, Any]:
    """Take a queued message back before the agent has it; answers the message.

    404 ``not_queued`` when nothing waits under ``message_id``: the agent has
    taken it in, or another tab took it back.
    """
    session = request.app.state.operator_registry.get_chat_session(chat_id)
    item: dict[str, str] | None
    if session is not None:
        item = await session.take_back(message_id)
    else:
        stored = chat_queue_store.read(chat_id)
        item = next((entry for entry in stored if entry["id"] == message_id), None)
        if item is not None:
            chat_queue_store.write(chat_id, [entry for entry in stored if entry is not item])
            item = {**item, "state": QUEUE_HELD}
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "not_queued", "message": "No message is queued under that id."},
        )
    return {"item": item}


@router.post("/api/chat/{chat_id}/permission", status_code=204)
async def answer_chat_permission(
    chat_id: str, body: PermissionAnswer, request: Request
) -> Response:
    """Answer a ``permission_request`` the chat's in-flight turn is waiting on.

    404 ``no_pending_request`` when nothing waits under ``request_id`` — the
    turn was stopped, or the request was already answered from another tab.
    """
    registry = request.app.state.operator_registry
    session = registry.get_chat_session(chat_id)
    if session is None or not await session.resolve_permission(
        body.request_id,
        allow=body.allow,
        answers=body.answers,
        message=body.message,
        for_session=body.for_session,
    ):
        raise HTTPException(
            status_code=404,
            detail={
                "error": "no_pending_request",
                "message": "No request is waiting under that id.",
            },
        )
    return Response(status_code=204)


async def _default_model(request: Request) -> str | None:
    """The deployment's default chat model, resolved once per app, off the event loop.

    The feed of a chat with no agent is asked again every few seconds, so the
    config is read on the first ask only. A model that cannot be resolved is
    kept as ``None`` too.
    """
    state = request.app.state
    if not hasattr(state, "chat_default_model"):
        state.chat_default_model = await asyncio.to_thread(default_chat_model, state.project_cwd)
    return cast("str | None", state.chat_default_model)


def _pending_models(request: Request) -> dict[str, str]:
    """Model choices made for chats that have no agent yet, by chat id."""
    state = request.app.state
    if not hasattr(state, "chat_pending_models"):
        state.chat_pending_models = {}
    return cast("dict[str, str]", state.chat_pending_models)


async def _chat_models(request: Request) -> list[str]:
    """The models a chat can switch to, resolved once per app, off the event loop."""
    state = request.app.state
    if not hasattr(state, "chat_models"):
        state.chat_models = await asyncio.to_thread(chat_models, state.project_cwd)
    return cast("list[str]", state.chat_models)


@router.get("/api/chat/models")
async def list_chat_models(request: Request) -> dict[str, Any]:
    """The models a chat can switch to, and the deployment's default."""
    return {"models": await _chat_models(request), "default": await _default_model(request)}


@router.post("/api/chat/{chat_id}/model")
async def choose_chat_model(chat_id: str, body: ModelChoice, request: Request) -> dict[str, str]:
    """Switch the model that answers in the chat, from its next prompt on.

    A chat with an agent switches at once and every tab is told with a
    ``model`` frame. A chat with none yet keeps the choice, and its first
    prompt starts the agent on it. A new conversation, or a new agent for the
    chat (a trip to the terminal and back), starts on the deployment's model.

    400 ``unknown_model`` for a model the provider does not serve; 409
    ``turn_in_progress`` while the agent is answering; 502
    ``model_switch_failed`` when the agent does not take the switch.
    """
    models = await _chat_models(request)
    if body.model not in models:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_model",
                "message": f"{body.model} is not a model this deployment serves.",
            },
        )
    session = request.app.state.operator_registry.get_chat_session(chat_id)
    if session is None or not session.is_active:
        pending = _pending_models(request)
        pending.pop(chat_id, None)
        if len(pending) >= _PENDING_MODELS_MAX:
            pending.pop(next(iter(pending)))
        pending[chat_id] = body.model
        return {"model": body.model}
    try:
        await session.set_model(body.model)
    except TurnInProgressError:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "turn_in_progress",
                "message": "The model can be switched once the agent has answered.",
            },
        ) from None
    except Exception:
        logger.warning("Could not switch chat %s to %s", chat_id, body.model, exc_info=True)
        raise HTTPException(
            status_code=502,
            detail={
                "error": "model_switch_failed",
                "message": f"The agent could not switch to {body.model}.",
            },
        ) from None
    return {"model": body.model}


@router.get("/api/chat/{chat_id}/events")
async def chat_events(chat_id: str, request: Request) -> Response:
    """A live feed of everything the chat's agent does, for any tab bound to it.

    Opens with a ``hello`` snapshot — whether a turn is running, its prompt,
    and the permission requests waiting — then carries every frame the agent
    emits, whichever tab asked: a reloaded tab picks a running turn back up,
    a second tab follows it, and a response the CLI starts on its own is seen.
    Frames carry ``seq``, so a tab that also holds the turn's own stream draws
    each frame once. 204 with no body while no agent runs for the chat yet: a fresh
    chat has none until its first prompt starts one. That is a normal state, not an
    error; the client retries slowly until a prompt starts one. The 204 names the
    model that will answer in :data:`CHAT_MODEL_HEADER`.
    """
    registry = request.app.state.operator_registry
    session = registry.get_chat_session(chat_id)
    if session is None or not session.is_active:
        model = _pending_models(request).get(chat_id) or await _default_model(request)
        return Response(status_code=204, headers={CHAT_MODEL_HEADER: model} if model else None)
    feed, hello = session.subscribe()

    async def stream():
        try:
            pending = [_strip_for_chat(frame) for frame in hello["pending"]]
            context = _strip_for_chat(hello["context"]) if hello["context"] else None
            yield _sse({**hello, "pending": pending, "context": context})
            while session.feed_open(feed):
                try:
                    frame = await asyncio.wait_for(feed.get(), timeout=HEARTBEAT_INTERVAL_S)
                except TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                yield _sse(_strip_for_chat(frame))
            # The agent is gone. Its last frames, the one that says so among
            # them, can still be queued: send them before the feed ends.
            if not session.is_active:
                while not feed.empty():
                    yield _sse(_strip_for_chat(feed.get_nowait()))
        finally:
            session.unsubscribe(feed)

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.delete("/api/chat/{chat_id}", status_code=204)
async def delete_chat(chat_id: str, request: Request) -> Response:
    """Tear down a chat session (idempotent).

    Delegates to :meth:`OperatorRegistry.terminate_chat_session`, which is
    busy-safe: an idle session is torn down directly; a busy one is
    interrupt-signalled, its stored quiesce/handler awaited within a bound, then
    hard-torn-down regardless. An unknown ``chat_id`` is a no-op. Always 204.
    """
    registry = request.app.state.operator_registry
    _pending_models(request).pop(chat_id, None)
    await registry.terminate_chat_session(chat_id)
    return Response(status_code=204)


@router.get("/api/chat/commands")
def list_chat_commands(request: Request) -> dict[str, Any]:
    """The slash commands the chat agent accepts in this project.

    Read from the directory the chat agent is started in, so every name listed
    is one the agent expands. The CLI's own built-ins (``/clear``, ``/compact``)
    and the commands the browser runs itself (``/mcp``) are listed beside the
    project's commands.
    """
    cwd: str = request.app.state.project_cwd
    return {"commands": [asdict(c) for c in list_chat_slash_commands(Path(cwd))]}


def _sse(event: dict[str, Any]) -> str:
    """Format an event dict as an SSE data line."""
    return f"data: {json.dumps(event)}\n\n"
