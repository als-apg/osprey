"""Hermetic demo-workspace seeding for the web-terminal contact sheet.

The contact-sheet renderer boots the *real* web terminal in every theme/agent
variant so the redesign can be reviewed in one artifact. To make every variant
look like the design mockups without a live agent (no provider, no hardware, no
network), it points the workspace panel at a pre-seeded workspace: a directory
of demo artifacts plus a canned agent transcript replayed into the terminal's
PTY.

This module owns that seed. :func:`seed_demo_workspace` writes an
``artifacts/artifacts.json`` index and its content files into a caller-provided
directory, shaped exactly like a store the product wrote itself, so the workspace
panel's :class:`~osprey.stores.artifact_store.ArtifactStore` loads it through its
own tolerant loader — no live save path, no artifact-server auto-launch. Every
entry shares one fixed :data:`DEMO_SESSION_ID` so the session-scoped panels stay
populated for a single fake session. :data:`DEMO_TRANSCRIPT_PATH` holds the
canned ANSI exchange; :func:`longest_transcript_line_width` guards it against the
narrow (~370px) terminal card.

The seed reads like accelerator control-room work — a storage-ring beam-current
trace and an orbit-response summary — not a generic demo.

:func:`hermetic_hub` composes the seed into the full capture stack: a real
artifacts backend serving the seeded store, and the real web-terminal hub wired
to it with a canned PTY (no live agent, no provider, no hardware).
:func:`capture_contact_sheet` drives a headless browser over that stack once per
entry in :data:`VARIANTS` (plus the :data:`EXTRA_VARIANTS` showcase cards),
then boots every supported subpanel's real app
(:data:`PANEL_SURFACES` — ARIEL, channels, knowledge, events, and the
Bluesky scan panel) and captures each in dark and light — always through the
hub's own iframe URL shape (``embedded=true`` + theme), so each card is the panel exactly as the
terminal embeds it — writing one viewport PNG per card.
:func:`compose_contact_sheet` folds them into a single self-contained
``contact-sheet.html`` — a tab strip with one tab per surface (hub first), each
tab holding that surface's cards — the one-click artifact the user
reviews. ``python -m docs.screenshots.contact_sheet --out DIR``
runs it end to end and prints the sheet path; ``--accents`` additionally renders
each hub variant under both accent candidates (blue vs teal) so the pending
accent decision can be made from real output. This
module is import-cheap (plotly/numpy, the interface apps, and Playwright are
imported only where used).
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

from osprey_connectors import control_context

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from playwright.sync_api import Page

    from osprey.stores.artifact_store import ArtifactEntry

# ---------------------------------------------------------------------------
# Fixed identifiers — the seed is fully deterministic so the contact sheet is
# byte-stable across runs and the fake session can be matched by later tasks.
# ---------------------------------------------------------------------------

#: One session id shared by every seeded artifact. The hermetic launcher writes
#: a fake session record with this exact UUID so the terminal confirms it
#: and every session-scoped panel resolves to the same populated session.
DEMO_SESSION_ID = "3f9a1c72-5e84-4b21-9d6a-8c0f2e1b7a44"

#: Stable artifact id of the seeded beam-current plot. The capture loop selects
#: this artifact so every variant's preview pane shows the real Plotly figure.
DEMO_PLOT_ARTIFACT_ID = "0a1b2c3d4e5f"

#: Absolute path to the committed canned transcript replayed into the PTY.
DEMO_TRANSCRIPT_PATH = Path(__file__).parent / "demo_transcript.txt"

#: Distinctive final line the transcript prints once playback is complete. The
#: capture step waits for this sentinel in the terminal before screenshotting,
#: so it must not collide with any real agent/tool output.
TRANSCRIPT_SENTINEL = "__OSPREY_SHEET_READY__"

#: The fake session's one user line, which the operator chat replays when
#: it resumes the demo session.
DEMO_OPENING_PROMPT = "Plot the storage ring beam current over the last hour."

#: Visible-column budget for a transcript line: the terminal card is ~370px, so
#: lines wider than this wrap and break the mockup-faithful layout.
MAX_CARD_LINE_WIDTH = 40

# Frozen index timestamp (kept near the docs capture anchor for tidiness).
_DEMO_UPDATED_ISO = "2024-03-18T11:59:00+00:00"

# Matches an ANSI SGR sequence in either its raw ``ESC[...m`` form or the
# printable ``\033[...m`` / ``\x1b[...m`` / ``\e[...m`` escapes the committed
# transcript stores (a player expands them at replay time). Used to compute a
# line's *visible* width — the number of columns it occupies in the terminal.
_ANSI_SGR = re.compile(r"(?:\x1b|\\033|\\x1b|\\e)\[[0-9;]*m")


def _visible_width(line: str) -> int:
    """Return the on-screen column count of one line (ANSI SGR codes removed)."""
    return len(_ANSI_SGR.sub("", line.rstrip("\n")))


def longest_transcript_line_width(path: Path | None = None) -> int:
    """Return the widest *visible* line in the canned transcript.

    The renderer asserts this stays within :data:`MAX_CARD_LINE_WIDTH` so the
    transcript never wraps in the narrow terminal card. Width is measured after
    stripping ANSI SGR escapes, since colour codes occupy no columns.
    """
    transcript = (path or DEMO_TRANSCRIPT_PATH).read_text(encoding="utf-8")
    return max((_visible_width(line) for line in transcript.splitlines()), default=0)


# ---------------------------------------------------------------------------
# Demo artifact content builders
# ---------------------------------------------------------------------------


def _beam_current_plot_html() -> str:
    """Render a storage-ring beam-current decay trace as standalone Plotly HTML.

    Deterministic (fixed RNG seed) so the plot is byte-stable. Emitted with
    ``include_plotlyjs=False`` to match the store's ``plot_html`` artifacts — the
    workspace panel supplies plotly.js.
    """
    import numpy as np
    import plotly.graph_objects as go

    minutes = np.linspace(0, 60, 600)
    lifetime_h = 8.4
    # Smooth exponential decay from a fresh fill, plus tiny measurement noise.
    current = 500.2 * np.exp(-(minutes / 60.0) / lifetime_h)
    rng = np.random.default_rng(1729)
    current = current + rng.normal(0.0, 0.02, current.size)

    fig = go.Figure()
    fig.add_scatter(
        x=minutes,
        y=current,
        mode="lines",
        name="SR beam current",
        line={"color": "#1f62c4", "width": 2},
    )
    fig.update_layout(
        title="Storage-ring beam current — last hour",
        xaxis_title="Minutes",
        yaxis_title="Current (mA)",
        template="plotly_white",
        margin={"l": 60, "r": 20, "t": 50, "b": 45},
    )
    # Pin the div id: Plotly otherwise mints a random UUID per render, which
    # would make the seeded plot non-deterministic across runs.
    return fig.to_html(include_plotlyjs=False, full_html=True, div_id="beam_current_last_hour")


def _orbit_summary_table_html() -> str:
    """A small orbit / BPM summary table (``table_html``)."""
    rows = [
        ("SR01C:BPM1", "-0.12", "0.08", "OK"),
        ("SR03C:BPM2", "0.31", "-0.04", "OK"),
        ("SR05C:BPM1", "0.02", "0.19", "OK"),
        ("SR07C:BPM3", "-0.44", "0.11", "WATCH"),
    ]
    body = "\n".join(
        f"    <tr><td>{name}</td><td>{x}</td><td>{y}</td><td>{flag}</td></tr>"
        for name, x, y, flag in rows
    )
    return (
        '<table class="artifact-table" border="0">\n'
        "  <thead>\n"
        "    <tr><th>BPM</th><th>x (mm)</th><th>y (mm)</th><th>Status</th></tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        f"{body}\n"
        "  </tbody>\n"
        "</table>\n"
    )


def _lifetime_note_markdown() -> str:
    """An operator-style analysis note (``markdown``)."""
    return (
        "# Beam current — last hour\n\n"
        "- Current now: **500.2 mA**\n"
        "- Fill decay is smooth; estimated lifetime **~8.4 h**.\n"
        "- Orbit stable: 48 BPMs, RMS orbit **42 µm**.\n"
        "- `SR07C:BPM3` reads slightly high — watch on the next scan.\n"
    )


def _orbit_response_stats_json() -> bytes:
    """A structured data artifact (``json``) with a compact stats summary."""
    data = {
        "measurement": "orbit_response",
        "beam_current_mA": 500.2,
        "lifetime_h": 8.4,
        "n_bpms": 48,
        "n_correctors": 96,
        "rms_orbit_um": 42,
        "worst_bpm": "SR07C:BPM3",
    }
    return json.dumps(data, indent=2).encode("utf-8")


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def seed_demo_workspace(workspace_root: Path) -> list[ArtifactEntry]:
    """Seed *workspace_root* with a hermetic demo artifact store.

    Writes ``<workspace_root>/artifacts/`` with one content file per demo
    artifact and an ``artifacts.json`` index in the store's own envelope shape,
    so :class:`~osprey.stores.artifact_store.ArtifactStore` loads it through its
    tolerant loader. Four artifact types are seeded (Plotly plot, HTML table,
    markdown, JSON data); every entry carries :data:`DEMO_SESSION_ID` and its
    ``description`` doubles as the caption. Returns the seeded
    entries in index order.

    This deliberately does *not* go through :meth:`ArtifactStore.save_file`,
    which would trigger the artifact-server auto-launch — the whole point is a
    quiet, side-effect-free directory the renderer can point a fresh store at.
    """
    from osprey.stores.artifact_store import ArtifactEntry

    artifacts_dir = workspace_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # (id, artifact_type, title, description caption, stem, mime, content, extra)
    specs: list[tuple[str, str, str, str, str, str, bytes, dict]] = [
        (
            DEMO_PLOT_ARTIFACT_ID,
            "plot_html",
            "Storage-ring beam current — last hour",
            "Beam current over the last hour; smooth decay, lifetime ~8.4 h.",
            "beam_current_last_hour.html",
            "text/html",
            _beam_current_plot_html().encode("utf-8"),
            {"category": "visualization", "tool_source": "execute"},
        ),
        (
            "1a2b3c4d5e6f",
            "table_html",
            "BPM orbit summary",
            "Orbit readings across 48 BPMs; SR07C:BPM3 flagged to watch.",
            "bpm_orbit_summary.html",
            "text/html",
            _orbit_summary_table_html().encode("utf-8"),
            {"category": "table", "tool_source": "execute"},
        ),
        (
            "2a3b4c5d6e7f",
            "markdown",
            "Beam lifetime note",
            "Operator note: current, decay, lifetime, and the orbit outlier.",
            "beam_lifetime_note.md",
            "text/markdown",
            _lifetime_note_markdown().encode("utf-8"),
            {"tool_source": "execute"},
        ),
        (
            "3a4b5c6d7e8f",
            "json",
            "Orbit response stats",
            "Structured orbit-response stats: 48 BPMs, 96 correctors, 42 µm RMS.",
            "orbit_response_stats.json",
            "application/json",
            _orbit_response_stats_json(),
            {
                "category": "data",
                "tool_source": "orbit_response",
                "summary": {"n_bpms": 48, "n_correctors": 96, "rms_orbit_um": 42},
            },
        ),
    ]

    base = datetime.fromisoformat(_DEMO_UPDATED_ISO)
    entries: list[ArtifactEntry] = []
    for offset, (art_id, art_type, title, desc, stem, mime, content, extra) in enumerate(specs):
        filename = f"{art_id}_{stem}"
        (artifacts_dir / filename).write_bytes(content)
        timestamp = base.replace(second=offset, tzinfo=UTC).isoformat()
        data_file = extra.pop("data_file", filename if art_type == "json" else "")
        entries.append(
            ArtifactEntry(
                id=art_id,
                artifact_type=art_type,
                title=title,
                description=desc,
                filename=filename,
                mime_type=mime,
                size_bytes=len(content),
                timestamp=timestamp,
                session_id=DEMO_SESSION_ID,
                data_file=data_file,
                **extra,
            )
        )

    index = {
        "version": 1,
        "updated": _DEMO_UPDATED_ISO,
        "entry_count": len(entries),
        "entries": [e.to_dict() for e in entries],
    }
    (artifacts_dir / "artifacts.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return entries


def seed_demo_knowledge_bundle(workspace_root: Path) -> Path:
    """Seed ``<workspace_root>/knowledge/`` with a tiny OKF markdown bundle.

    An OKF bundle is just a directory tree of markdown documents, so a
    handful of control-room-flavoured pages is enough for the knowledge
    panel to render a populated tree + document instead of its guarded
    not-configured shell. Returns the bundle directory.
    """
    bundle = workspace_root / "knowledge"
    (bundle / "devices").mkdir(parents=True, exist_ok=True)
    (bundle / "index.md").write_text(
        "# Storage Ring Operations\n\n"
        "Facility knowledge for the demo storage ring: device references and\n"
        "operating notes used by the control-room assistant.\n",
        encoding="utf-8",
    )
    (bundle / "devices" / "bpm.md").write_text(
        "# Beam Position Monitors\n\n"
        "48 BPMs around the ring report the closed orbit. Typical RMS orbit\n"
        "is below 50 µm during user operations.\n",
        encoding="utf-8",
    )
    (bundle / "devices" / "correctors.md").write_text(
        "# Orbit Correctors\n\n"
        "96 corrector magnets (horizontal and vertical) hold the golden orbit.\n"
        "Setpoints end in `:SP`; readbacks end in `:RB`.\n",
        encoding="utf-8",
    )
    return bundle


# ---------------------------------------------------------------------------
# Hermetic capture stack
# ---------------------------------------------------------------------------


class HermeticHub(NamedTuple):
    """Handles the capture step needs from a live, hermetic web-terminal stack.

    ``base_url`` is the running hub; ``artifact_url`` its embedded artifacts
    backend. ``project_dir`` is the seeded, throwaway project the hub treats as
    its cwd; ``session_dir`` is where the hub's :class:`SessionDiscovery` looks
    for session transcripts (``~/.claude/projects/<encoded>/``), so the capture
    step writes its one fake session record there for the terminal to
    resume and confirm. All four are torn down when :func:`hermetic_hub` exits.

    The e2e seams ride along: ``record`` is the hub's agent record (the real
    reader over what the real tailer ingested from ``session_dir``), ``chat``
    the scripted chat child's controls and turn log, and ``naming`` the stubbed
    naming call's controls and call log.
    """

    base_url: str
    artifact_url: str
    project_dir: Path
    session_dir: Path
    record: HermeticRecord | None = None
    chat: FakeChat | None = None
    naming: NamingSeam | None = None
    app: Any = None
    """The hub's own ASGI app, for a caller that sets what a host sets on it."""


# ---------------------------------------------------------------------------
# The agent record: the real reader over rows the real tailer ingested
# ---------------------------------------------------------------------------

#: Days of transcript the hermetic record ingests. The capture's demo session
#: is dated 2024, far behind a deployment's retention floor, and must still be
#: read back; nothing here is ever retained beyond the hub's life anyway.
_HERMETIC_RETENTION_DAYS = 365 * 100


def _client_answer(answer: Any) -> Any:
    """A reader's ``ReadAnswer`` as the record client hands it back over the wire."""
    from osprey.agent_record.client import ClientAnswer

    body = answer.to_json()
    if body.get("status") != "ok":
        return ClientAnswer.failed(body.get("reason") or "the record is unavailable")
    return ClientAnswer(
        data=json.loads(json.dumps(body["data"])),
        complete=body["complete"],
        next=body["next"],
        newer=body["newer"],
        more=body["more"],
        reason=body["reason"],
    )


class HermeticRecord:
    """The hub's agent record: the record's own reader over its own ingest path.

    An embedded record store is filled by the record's
    :class:`~osprey.agent_record.ingest.tailer.TranscriptTailer` from the
    session directory, filed as this terminal user's transcript root, and
    answered by :class:`~osprey.agent_record.reader.RecordReader` in the
    record's whole view (the hub keeps its own identity's rows itself; a
    person scope would need the deployment roster this project has none of)
    -- the rows, prompts, ``message_count`` and timelines a deployed
    record serves, with no record service. Each read first polls the tailer
    once, which is what a drain waits for in a deployment, so a transcript the
    chat child just wrote is read back at once. The answers have the record
    client's shape (``ClientAnswer``, JSON data); an argument the reader
    refuses answers as the service's 400 does (``rejected``).
    """

    def __init__(self, backend: Any, session_dir: Path, identity: str) -> None:
        from osprey.agent_record.contract import All
        from osprey.agent_record.identities import TERMINAL_TRANSCRIPT_VOLUME_SUFFIX
        from osprey.agent_record.ingest.tailer import TranscriptTailer
        from osprey.agent_record.reader import RecordReader

        root = f"{identity}{TERMINAL_TRANSCRIPT_VOLUME_SUFFIX}"
        self.identity = identity
        self._lock = threading.Lock()
        self._tailer = TranscriptTailer(
            backend,
            {root: session_dir},
            None,
            retention_days=_HERMETIC_RETENTION_DAYS,
            prefixes={root: f"{session_dir.name}/"},
        )
        self._reader = RecordReader(backend, None)
        self._scope = All()

    def ingest(self) -> Any:
        """Poll the session directory once; the tailer's report."""
        with self._lock:
            return self._tailer.poll_once()

    def _read(self, method: str, *args: Any, **kwargs: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        # The drain and the narrowing are the service's; the poll below is the drain.
        for name in ("wait", "narrow_session", "narrow_runs"):
            kwargs.pop(name, None)
        with self._lock:
            self._tailer.poll_once()
            try:
                answer = getattr(self._reader, method)(self._scope, *args, **kwargs)
            except ValueError as exc:
                return ClientAnswer.rejected(f"agent-record refused the read (400): {exc}")
        return _client_answer(answer)

    def list_sessions(self, **kwargs: Any) -> Any:
        return self._read("list_sessions", **kwargs)

    def session_users(self, **kwargs: Any) -> Any:
        return self._read("session_users", **kwargs)

    def timeline(self, session_id: str, **kwargs: Any) -> Any:
        return self._read("timeline", session_id, **kwargs)

    def agent_timeline(self, session_id: str, agent_id: str, **kwargs: Any) -> Any:
        return self._read("agent_timeline", session_id, agent_id, **kwargs)

    def full_entry(self, key: str, **kwargs: Any) -> Any:
        return self._read("full_entry", key, **kwargs)

    def run(self, run_id: str, **kwargs: Any) -> Any:
        return self._read("run", run_id, **kwargs)

    def run_timeline(self, run_id: str, **kwargs: Any) -> Any:
        return self._read("run_timeline", run_id, **kwargs)


# ---------------------------------------------------------------------------
# Transcript lines, as the Claude Code CLI writes them
# ---------------------------------------------------------------------------


def _transcript_line(role: str, transcript_id: str, content: Any, when: datetime) -> str:
    """One ``user``/``assistant`` line of ``<transcript_id>.jsonl``."""
    message: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant":
        message["model"] = "claude-hermetic"
    return json.dumps(
        {
            "type": role,
            "uuid": str(uuid.uuid4()),
            "sessionId": transcript_id,
            "timestamp": when.isoformat(),
            "message": message,
        }
    )


def _append_transcript(session_dir: Path, transcript_id: str, lines: list[str]) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    with (session_dir / f"{transcript_id}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(f"{line}\n" for line in lines))


def _exchange(transcript_id: str, prompt: str, reply: str, when: datetime) -> list[str]:
    """A prompt and its answer, one second apart."""
    return [
        _transcript_line("user", transcript_id, prompt, when),
        _transcript_line(
            "assistant",
            transcript_id,
            [{"type": "text", "text": reply}],
            when + timedelta(seconds=1),
        ),
    ]


def _clear_lines(transcript_id: str, when: datetime) -> list[str]:
    """What ``/clear`` opens its new transcript with: the command echo and its output."""
    return [
        _transcript_line(
            "user",
            transcript_id,
            "<command-name>/clear</command-name>\n<command-message>clear</command-message>",
            when,
        ),
        _transcript_line(
            "user", transcript_id, "<local-command-stdout></local-command-stdout>", when
        ),
    ]


# ---------------------------------------------------------------------------
# The scripted chat child
# ---------------------------------------------------------------------------

#: An attachment line the composer writes under a prompt (``- <path> (<size>)``).
_UPLOAD_LINE = re.compile(r"^- (?P<path>\S+) \(", re.MULTILINE)


class ChatTurn(NamedTuple):
    """One turn the scripted chat child ran."""

    prompt: str
    session_key: str
    #: The transcript the turn was written to (the new one for a ``/clear``).
    transcript_id: str
    #: The artifact the turn saved; ``None`` for a ``/clear``.
    artifact_id: str | None
    #: The uploaded files the prompt carried that the child read, by path.
    uploads: tuple[str, ...] = ()


class FakeChat:
    """The scripted chat child the hermetic hub's operator chat runs on.

    It stands in for the Claude Code CLI at the one seam the agent runner
    constructs it (``ClaudeSDKClient``), so the hub's real chat route,
    hand-off door, turn guard, transcript map, ledger writes and upload stamp
    all run as deployed. Per prompt it answers like the CLI: an ``init`` naming
    the transcript it is on, then

    - for ``/clear``: a fresh transcript opened with the command's echo, and a
      result naming it -- the move the route then records in the ledger;
    - otherwise: the prompt and a reply appended to the transcript, the
      prompt's uploads read (each ``- <path> (`` line that names a file), and
      one markdown artifact saved through the real :class:`ArtifactStore`
      under the session key, as the agent's tools save theirs.

    ``replies`` overrides the reply per exact prompt; ``delay_s`` holds every
    turn open that long before it answers, so a test can see the streaming
    guard hold. ``asks`` makes a turn ask the operator about a tool call first, by
    exact prompt, and its reply then says the answer. ``turns`` lists what ran.
    """

    def __init__(self, project_dir: Path, session_dir: Path) -> None:
        self.project_dir = project_dir
        self.session_dir = session_dir
        self.replies: dict[str, str] = {}
        self.asks: dict[str, tuple[str, dict[str, Any]]] = {}
        self.delay_s = 0.0
        self.turns: list[ChatTurn] = []

    def client(self, *args: Any, **kwargs: Any) -> _FakeChatClient:
        """The factory patched in for ``ClaudeSDKClient``."""
        return _FakeChatClient(self, kwargs.get("options"))

    def _reply(self, prompt: str, uploads: list[Path]) -> str:
        if prompt in self.replies:
            return self.replies[prompt]
        first = prompt.strip().splitlines()[0] if prompt.strip() else ""
        reply = f"Done: {first[:80]}"
        for path in uploads:
            reply += f"\n\nRead {path.name} ({path.stat().st_size} bytes)."
        return reply

    def run_turn(self, key: str, transcript_id: str, prompt: str) -> str:
        """Write one ordinary turn (blocking file and index I/O); its reply."""
        from osprey.stores.artifact_store import ArtifactStore

        uploads = [Path(m["path"]) for m in _UPLOAD_LINE.finditer(prompt)]
        uploads = [p for p in uploads if p.is_file()]
        reply = self._reply(prompt, uploads)
        _append_transcript(
            self.session_dir, transcript_id, _exchange(transcript_id, prompt, reply, _now())
        )
        entry = ArtifactStore(workspace_root=self.project_dir, auto_launch=False).save_file(
            reply.encode("utf-8"),
            "reply.md",
            "markdown",
            title=f"Reply: {prompt.strip()[:48]}",
            mime_type="text/markdown",
            tool_source="hermetic_chat",
            session_id=key,
        )
        self.turns.append(
            ChatTurn(prompt, key, transcript_id, entry.id, tuple(str(p) for p in uploads))
        )
        return reply

    def clear(self, key: str, prompt: str) -> str:
        """Open the transcript a ``/clear`` moves the child to; its id."""
        transcript_id = str(uuid.uuid4())
        _append_transcript(self.session_dir, transcript_id, _clear_lines(transcript_id, _now()))
        self.turns.append(ChatTurn(prompt, key, transcript_id, None))
        return transcript_id


def _now() -> datetime:
    return datetime.now(UTC)


def _is_clear(prompt: str) -> bool:
    words = prompt.strip().split()
    return bool(words) and words[0] == "/clear"


class _FakeChatClient:
    """One chat child: the ``ClaudeSDKClient`` slice the agent runner drives."""

    def __init__(self, chat: FakeChat, options: Any) -> None:
        self._chat = chat
        self.options = options
        env = dict(getattr(options, "env", None) or {})
        session_id = getattr(options, "session_id", None)
        self._key = (
            env.get("OSPREY_SESSION_ID")
            or env.get("OSPREY_TELEMETRY_SESSION_ID")
            or session_id
            or ""
        )
        # A resume continues the named transcript; a fresh child writes under its key.
        self._transcript = getattr(options, "resume", None) or session_id or str(uuid.uuid4())
        self._pending: asyncio.Queue[str] = asyncio.Queue()
        self._interrupted = asyncio.Event()

    async def __aenter__(self) -> _FakeChatClient:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def query(self, prompt: str) -> None:
        self._interrupted.clear()
        self._pending.put_nowait(prompt)

    async def interrupt(self) -> None:
        self._interrupted.set()

    async def stop_task(self, task_id: str) -> None:  # noqa: ARG002
        return None

    async def get_context_usage(self) -> dict[str, Any]:
        return {"totalTokens": 1200, "rawMaxTokens": 200_000, "percentage": 1}

    async def receive_response(self):
        from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, TextBlock

        prompt = await self._pending.get()
        yield SystemMessage(subtype="init", data={"session_id": self._transcript})
        if self._chat.delay_s > 0:
            with suppress(TimeoutError):
                await asyncio.wait_for(self._interrupted.wait(), self._chat.delay_s)
        if prompt in self._chat.asks:
            tool_name, tool_input = self._chat.asks[prompt]
            answer = await self.options.can_use_tool(
                tool_name, tool_input, SimpleNamespace(tool_use_id=None)
            )
            self._chat.replies[prompt] = f"The operator said {type(answer).__name__}"
        if _is_clear(prompt):
            self._transcript = await asyncio.to_thread(self._chat.clear, self._key, prompt)
        else:
            reply = await asyncio.to_thread(
                self._chat.run_turn, self._key, self._transcript, prompt
            )
            yield AssistantMessage(content=[TextBlock(reply)], model="claude-hermetic")
        yield ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=10,
            is_error=False,
            num_turns=1,
            session_id=self._transcript,
            total_cost_usd=0.0,
        )


# ---------------------------------------------------------------------------
# The naming seam
# ---------------------------------------------------------------------------


class NamingSeam:
    """The stubbed ``aget_chat_completion`` the hub's session namer calls.

    The real :func:`~osprey.services.session_naming.name_session` and
    :class:`~osprey.services.session_naming.SessionNamer` run; only the model
    call is replaced. Each call waits ``delay_s`` (settable at any time), then
    answers ``titles[prompt]`` when given, else ``"Named: <first words>"``;
    with ``fail`` set it raises instead, as an unreachable provider does.
    The prompt is the text the namer put between its ``<message>`` tags.
    ``calls`` lists the prompts asked about.
    """

    def __init__(self) -> None:
        self.delay_s = 0.0
        self.fail = False
        self.titles: dict[str, str] = {}
        self.calls: list[str] = []

    async def complete(self, *, chat_request: Any, **kwargs: Any) -> str:
        turn = chat_request.messages[-1].content
        tagged = re.search(r"<message>\n(.*)\n</message>", turn, re.DOTALL)
        prompt = tagged.group(1) if tagged else turn
        self.calls.append(prompt)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("the hermetic naming seam was told to fail")
        return self.titles.get(prompt) or "Named: " + " ".join(prompt.split()[:4])


# ---------------------------------------------------------------------------
# The e2e seeds: session transcripts, ledger, meta and an extension type
# ---------------------------------------------------------------------------


class SeededSession(NamedTuple):
    """One seeded transcript: its session key, id and first prompt."""

    session_key: str
    transcript_id: str
    prompt: str


#: The seeded conversations, oldest first. The RF key was ``/clear``-ed once,
#: so it has two transcripts; its first is the key itself, as for any key.
SEEDED_SESSIONS: tuple[SeededSession, ...] = (
    SeededSession(
        "5b1e0c3a-7d42-4f19-8a6e-2c9d4b7f1a01",
        "5b1e0c3a-7d42-4f19-8a6e-2c9d4b7f1a01",
        "Check the RF cavity temperatures in sector 3.",
    ),
    SeededSession(
        "5b1e0c3a-7d42-4f19-8a6e-2c9d4b7f1a01",
        "8c2f1d4b-9e53-4a2a-9b7f-3d0e5c8a2b02",
        "Summarise the orbit response measurement.",
    ),
    SeededSession(
        "9d3a2e5c-0f64-4b3b-8c80-4e1f6d9b3c03",
        "9d3a2e5c-0f64-4b3b-8c80-4e1f6d9b3c03",
        "Show the beam profile at the injection screen.",
    ),
)

#: The extension type the e2e seeds declare, and its stub viewer module.
BEAM_PROFILE_KIND = "beam_profile"
#: What the stub viewer renders: a marker element naming the viewer and ``ctx.theme``.
BEAM_PROFILE_MARKER_CLASS = "hermetic-beam-profile-viewer"
_BEAM_PROFILE_VIEWER_JS = f"""\
// Hermetic stub viewer for the {BEAM_PROFILE_KIND!r} extension type.
// It renders one marker naming itself and the theme it was handed, and throws
// for an artifact whose metadata asks it to (the fallback path).
export function render(container, artifact, ctx) {{
  if (artifact && artifact.metadata && artifact.metadata.viewer_throws) {{
    throw new Error("hermetic beam_profile viewer was told to throw");
  }}
  const marker = document.createElement("div");
  marker.className = "{BEAM_PROFILE_MARKER_CLASS}";
  marker.dataset.viewer = "{BEAM_PROFILE_KIND}";
  marker.dataset.theme = String(ctx && ctx.theme);
  marker.textContent = `{BEAM_PROFILE_KIND} viewer (theme: ${{marker.dataset.theme}})`;
  container.replaceChildren(marker);
}}
"""


def seed_e2e(
    project_dir: Path, session_dir: Path, *, now: datetime | None = None
) -> dict[str, Any]:
    """Seed the sessions the e2e suite reads, through the writers that make them.

    Writes each :data:`SEEDED_SESSIONS` transcript (a prompt and its answer,
    the second RF transcript opened by its ``/clear``) where the CLI files
    them, appends their ledger rows, stamps the session meta's
    ``naming_since`` a day before the oldest one (so every seeded row is one
    the namer may name), writes the :data:`BEAM_PROFILE_KIND` stub viewer
    under ``viewers/`` and saves one ``beam_profile`` artifact under its
    session key through the real store. Must run with the agent-data root
    already stamped, as :func:`hermetic_hub` calls it.

    Returns:
        The ``artifact_server`` config block declaring the extension type.
    """
    from osprey.interfaces.web_terminal import session_meta
    from osprey.stores import session_ledger
    from osprey.stores.artifact_store import ArtifactStore

    now = now or _now()
    first = now - timedelta(hours=2 * len(SEEDED_SESSIONS))
    state_dir = session_meta.ledger_state_dir()
    keys_seen: set[str] = set()
    for n, seeded in enumerate(SEEDED_SESSIONS):
        when = first + timedelta(hours=2 * n)
        lines = (
            [] if seeded.session_key not in keys_seen else _clear_lines(seeded.transcript_id, when)
        )
        keys_seen.add(seeded.session_key)
        lines += _exchange(
            seeded.transcript_id,
            seeded.prompt,
            f"Done: {seeded.prompt}",
            when + timedelta(seconds=5),
        )
        _append_transcript(session_dir, seeded.transcript_id, lines)
        session_ledger.append(state_dir, seeded.session_key, seeded.transcript_id, when)

    meta_path = session_meta.store_path()
    if meta_path is not None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "sessions": {},
                    "last_active": None,
                    "naming_since": (first - timedelta(days=1)).isoformat(),
                }
            ),
            encoding="utf-8",
        )

    viewer = project_dir / "viewers" / f"{BEAM_PROFILE_KIND}.js"
    viewer.parent.mkdir(parents=True, exist_ok=True)
    viewer.write_text(_BEAM_PROFILE_VIEWER_JS, encoding="utf-8")
    profile_session = SEEDED_SESSIONS[-1]
    ArtifactStore(workspace_root=project_dir, auto_launch=False).save_file(
        json.dumps({"sigma_x_um": 112.0, "sigma_y_um": 9.4}).encode("utf-8"),
        "beam_profile.json",
        "json",
        title="Injection screen beam profile",
        mime_type="application/json",
        tool_source="hermetic_seed",
        session_id=profile_session.session_key,
        kind=BEAM_PROFILE_KIND,
    )
    return {
        "artifact_server": {
            "extension_types": {
                BEAM_PROFILE_KIND: {
                    "label": "Beam Profile",
                    "base_form": "plots",
                    "viewer": f"viewers/{BEAM_PROFILE_KIND}.js",
                }
            }
        }
    }


def _replay_shell_command(transcript_path: Path) -> list[str]:
    """Shell argv that paints the canned transcript into the PTY, then idles.

    The committed transcript stores ANSI SGR codes as printable ``\\033[...m``
    escapes (so the file stays plain ASCII), so it is replayed with ``printf
    %b`` — which expands them to real escape bytes — rather than a bare ``cat``,
    which would print the escapes literally. The trailing ``sleep`` keeps the
    PTY (and its rendered output) alive for the screenshot.
    """
    quoted = shlex.quote(str(transcript_path.resolve()))
    replay = f"printf '%b\\n' \"$(cat {quoted})\"; sleep 3600"
    return ["bash", "-c", replay]


def prefix_stand_in(app: Any, prefix: str) -> Any:
    """ASGI wrapper doing what nginx does in front of a per-user terminal.

    The browser asks for ``/u/<login>/...`` and the app is handed the path with
    the prefix removed (bare ``/u/<login>`` is ``/``); the ``lifespan`` scope
    passes through untouched so the app's start-up still runs.
    """

    async def asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            if scope["path"] == prefix:
                scope = dict(scope, path="/")
            elif scope["path"].startswith(f"{prefix}/"):
                scope = dict(scope, path=scope["path"][len(prefix) :])
        await app(scope, receive, send)

    return asgi


@contextmanager
def hermetic_hub(
    *,
    seed: Callable[[Path, Path], None] | None = None,
    e2e: bool = False,
    custom_panels: Sequence[dict[str, Any]] = (),
    url_prefix: str = "",
    wrap: Callable[[Any], Any] | None = None,
) -> Iterator[HermeticHub]:
    """Boot the full hermetic capture stack; yield a :class:`HermeticHub`.

    Creates a throwaway project directory, seeds it with the demo artifact store
    (:func:`seed_demo_workspace`), then brings up two real servers on free ports:

    1. the artifacts backend — ``artifacts.create_app(workspace_root=<seeded>)``
       — serving the seeded store, and
    2. the web-terminal hub — ``web_terminal.create_app(...)`` — with a canned
       PTY that replays the transcript, its ``project_dir`` pointed at the seeded
       directory so the session store resolves to a controlled location.

    The hub is wired to the pre-launched artifacts backend with the three patches
    the visual-regression harness uses (``_load_web_config`` → the seeded
    watch_dir, ``_load_panel_config`` → artifacts-only, ``_launch_panel_server``
    → the already-running backend URL), so no extra server is spawned and no live
    agent is involved. Three seams stand in for what a deployment runs beside the
    hub, each at the narrowest point the product reaches it through:

    - the agent record is a :class:`HermeticRecord` -- the record's own tailer
      and reader over an embedded store under the project -- so session rows,
      prompts and timelines are what a deployed record makes of the
      transcripts in ``session_dir``;
    - the operator chat's child is a :class:`FakeChat` patched in for
      ``ClaudeSDKClient``, so a chat turn runs the real route end to end;
    - the session namer's model call is a :class:`NamingSeam` patched in for
      ``aget_chat_completion`` (and the namer is installed even though the throwaway
      project has no config to resolve a provider from).

    On exit both servers stop and both the project directory and its
    ``~/.claude/projects/<encoded>/`` session directory are removed.

    ``seed``, when given, is called as ``seed(project_dir, session_dir)`` after
    the demo seed and the agent-data-root stamp but before either server boots,
    so a caller can grow the store (or write transcripts and their key map
    under the stamped root) and have the backend load it at start-up. It adds
    no record rows of its own: the record ingests whatever transcripts it
    writes. ``e2e`` adds :func:`seed_e2e`'s sessions, ledger rows, naming
    cutoff and ``beam_profile`` extension type (off for the contact sheet,
    whose cards must stay byte-stable). ``custom_panels`` adds config-declared
    panels beside the artifacts panel, in the form ``_load_panel_config`` returns.

    ``url_prefix`` (``/u/<login>``) serves the hub the way a multi-user
    deployment does: the app self-addresses under the prefix and is reached
    through :func:`prefix_stand_in`, so the page names its login from it, and
    ``base_url`` ends in the prefix. ``wrap``, when given, wraps the hub's ASGI
    app (behind the prefix) before it is served.
    """
    from osprey.agent_record.backends.embedded import EmbeddedBackend
    from osprey.agent_runner.project_paths import encode_claude_project_path
    from osprey.interfaces._serving import run_app_server
    from osprey.registry.web import panel_url_state_attr
    from osprey.stores import type_registry
    from osprey_connectors.identity import acting_identity

    project_dir = Path(tempfile.mkdtemp(prefix="osprey-contact-sheet-")).resolve()
    session_dir = Path.home() / ".claude" / "projects" / encode_claude_project_path(project_dir)
    try:
        seed_demo_workspace(project_dir)
        shell_command = _replay_shell_command(DEMO_TRANSCRIPT_PATH)

        with ExitStack() as stack:
            # Both apps below claim a control-context record at lifespan, and the
            # artifacts backend resolves an agent-data root of its own. Neither
            # reads ``project_dir`` for that: unstamped, both resolve to whatever
            # checkout this process runs from and write into it. Stamped here,
            # inside the throwaway tree that is already torn down below, so the
            # word "hermetic" holds for the capture harness as well as for the
            # test that drives it.
            stack.enter_context(
                mock.patch.dict(
                    os.environ,
                    {"OSPREY_AGENT_DATA_ROOT": str(project_dir / "var" / "agent_data")},
                )
            )
            # The stores' location is cached per process; read it under the stamp.
            control_context.invalidate_cache()
            stack.callback(control_context.invalidate_cache)
            if e2e:
                # The hub sites its server-side stores (the uploads' artifact
                # store among them) under the shared data root; a deployment's
                # artifacts backend serves that same root. Pointed at the
                # backend's store here, so what the real writers save -- the
                # composer's uploads, the approval hook, the executor -- is
                # what the tree lists.
                stack.enter_context(
                    mock.patch(
                        "osprey_connectors.workspace.resolve_shared_data_root",
                        return_value=project_dir,
                    )
                )
            extension_config = seed_e2e(project_dir, session_dir) if e2e else None
            if not e2e:
                # The demo artifacts carry DEMO_SESSION_ID, but nothing here gives
                # the ledger a row for it (a deployment gets one from the spawn, a
                # turn end or the startup backfill; the capture runs none of them),
                # so no session would list them. Append the row a resumed
                # pre-feature session has: (key, key, epoch).
                from osprey.interfaces.web_terminal import session_meta
                from osprey.stores import session_ledger

                state_dir = session_meta.ledger_state_dir()
                state_dir.mkdir(parents=True, exist_ok=True)
                session_ledger.append(
                    state_dir, DEMO_SESSION_ID, DEMO_SESSION_ID, session_ledger.EPOCH
                )
            if seed is not None:
                seed(project_dir, session_dir)

            from osprey.interfaces.artifacts.app import create_app as create_artifacts_app

            artifacts_app = create_artifacts_app(workspace_root=project_dir)
            if extension_config is not None:
                # Installed after the backend's own config priming, which would
                # otherwise reload the registry from whatever config the cwd has.
                registry = type_registry.load_extension_types(
                    config=extension_config, project_root=project_dir, entry_points=()
                )
                stack.enter_context(mock.patch.object(type_registry, "_EXTENSION_TYPES", registry))
            artifact_url = stack.enter_context(run_app_server(artifacts_app))

            # Wire the hub to the already-running backend without spawning
            # another one (mirrors tests/interfaces/design_system/test_visual.py).
            app_mod = "osprey.interfaces.web_terminal.app"
            stack.enter_context(
                mock.patch(
                    f"{app_mod}._load_web_config", return_value={"watch_dir": str(project_dir)}
                )
            )
            stack.enter_context(
                mock.patch(
                    f"{app_mod}._load_panel_config",
                    return_value=({"artifacts"}, list(custom_panels), None),
                )
            )
            stack.enter_context(
                mock.patch(
                    f"{app_mod}._launch_panel_server",
                    side_effect=lambda a, key: setattr(
                        a.state, panel_url_state_attr(key), artifact_url
                    ),
                )
            )

            session_dir.mkdir(parents=True, exist_ok=True)
            backend = stack.enter_context(EmbeddedBackend(project_dir / "var" / "record.duckdb"))
            record = HermeticRecord(backend, session_dir, acting_identity())
            stack.enter_context(
                mock.patch(
                    "osprey.interfaces.web_terminal.routes.session.record_client",
                    new=lambda: record,
                )
            )

            chat = FakeChat(project_dir, session_dir)
            seam = "osprey.interfaces.web_terminal.operator_session"
            for target, value in (
                (f"{seam}.HAS_SDK", True),
                ("osprey.interfaces.web_terminal.routes.chat.HAS_SDK", True),
                ("osprey.agent_runner.session.ClaudeSDKClient", chat.client),
                (f"{seam}.validate_project_directory", lambda _cwd: []),
                (f"{seam}.get_facility_timezone", lambda: None),
            ):
                stack.enter_context(mock.patch(target, value))
            stack.enter_context(
                mock.patch(
                    f"{seam}.build_system_prompt",
                    return_value={"type": "preset", "preset": "claude_code"},
                )
            )

            naming = NamingSeam()
            stack.enter_context(
                mock.patch("osprey.models.completion.aget_chat_completion", naming.complete)
            )
            stack.enter_context(
                mock.patch(
                    "osprey.services.session_naming._naming_route",
                    return_value=("hermetic", "fast-model", {}),
                )
            )

            from osprey.interfaces.web_terminal.app import create_app as create_hub_app
            from osprey.services.session_naming import SessionNamer

            if url_prefix:
                stack.enter_context(
                    mock.patch(f"{app_mod}.compute_url_prefix", return_value=url_prefix)
                )
            hub_app = create_hub_app(shell_command=shell_command, project_dir=project_dir)
            served = wrap(hub_app) if wrap is not None else hub_app
            if url_prefix:
                served = prefix_stand_in(served, url_prefix)
            base_url = stack.enter_context(run_app_server(served)) + url_prefix
            if getattr(hub_app.state, "session_namer", None) is None:
                hub_app.state.session_namer = SessionNamer(hub_app, project_dir=project_dir)

            yield HermeticHub(
                base_url=base_url,
                artifact_url=artifact_url,
                project_dir=project_dir,
                session_dir=session_dir,
                record=record,
                chat=chat,
                naming=naming,
                app=hub_app,
            )
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)
        shutil.rmtree(session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Per-variant capture
# ---------------------------------------------------------------------------

#: The theme/agent variants captured, in output order: dark and light crossed
#: with the Agent tile's two surfaces, so one sheet shows every shell the hub
#: ships. :data:`_FULL_MATRIX` mirrors this set as the completeness invariant the
#: run asserts against.
VARIANTS: list[tuple[str, str]] = [
    ("dark", "chat"),
    ("dark", "terminal"),
    ("light", "chat"),
    ("light", "terminal"),
]

#: The four theme×agent cells a complete base contact sheet must contain. Kept as
#: an explicit invariant (not derived from :data:`VARIANTS`) so a regression that
#: drops a cell from ``VARIANTS`` fails the run loudly instead of shipping a
#: silently short sheet.
_FULL_MATRIX: frozenset[tuple[str, str]] = frozenset(
    {("dark", "chat"), ("dark", "terminal"), ("light", "chat"), ("light", "terminal")}
)

#: The themes every subpanel section captures, dark first.
_PANEL_THEMES: tuple[str, ...] = ("dark", "light")

#: Transition-showcase captures beyond the base matrix, as (theme, agent) rows:
#: the retro theme family, the sidebar shell wearing the old palette. Hub-only;
#: the base 2×2 and the per-panel sections are untouched.
EXTRA_VARIANTS: list[tuple[str, str]] = [
    ("retro-dark", "terminal"),
    ("retro-light", "terminal"),
]


class Stage(NamedTuple):
    """A named UI state a capture drives the hub into before its shot."""

    label: str
    run: Callable[[Page], None]


def _open_more_menu(page: Page) -> None:
    """Open the sidebar's ☰ More menu and wait for it to show."""
    page.locator("#more-btn").click(timeout=_NAV_TIMEOUT_MS)
    page.locator("#more-menu").wait_for(state="visible", timeout=_NAV_TIMEOUT_MS)


#: A named UI state a capture drives the page into after boot and before the
#: shot. The doc-screenshot registry (``docs/screenshots/recipes.py``) names
#: these keys.
STAGES: dict[str, Stage] = {
    "more_menu": Stage("the sidebar's More menu open", _open_more_menu),
}


class CapturedVariant(NamedTuple):
    """One captured variant and the labels the contact sheet shows for it."""

    theme: str
    #: Which surface the Agent tile shows; ``None`` on a subpanel card.
    agent: str | None
    accent: str | None
    filename: str
    #: Which surface the card belongs to: ``"hub"`` for the full web-terminal
    #: shell (the original sheet), or a :data:`PANEL_SURFACES` id for one of
    #: the per-subpanel sections.
    surface: str = "hub"


_TERMINAL_VIEWPORT = {"width": 1280, "height": 800}

# Generous timeouts: the hub boots real servers and loads xterm/plotly from a
# CDN, so first paint and the canned PTY replay can take a few seconds.
_NAV_TIMEOUT_MS = 30_000
_SETTLE_MS = 600  # let the theme swap + layout settle (mirrors the visual suite)
_PLOT_DRAWN_MS = 30_000  # Plotly.js draws in the preview frame; the shot requires it

#: The line path of the beam-current plot's drawn trace. ``.plotly-graph-div``
#: is in the served HTML before Plotly runs, while ``.js-plotly-plot`` and the
#: trace's ``path.js-line`` exist only once Plotly has drawn. The artifacts
#: server keeps ``.js-plotly-plot`` ``visibility: hidden`` until the chart is
#: re-themed, so a *visible* line path means the plot is drawn and revealed.
_PLOT_DRAWN_SELECTOR = ".js-plotly-plot .scatterlayer .trace path.js-line"


def _variant_filename(theme: str, agent: str | None, accent: str | None = None) -> str:
    """Output PNG name for one variant (agent/accent suffixes only when set)."""
    stem = f"web_terminal_{theme}"
    if agent is not None:
        stem += f"_{agent}"
    if accent is not None:
        stem += f"_{accent}"
    return f"{stem}.png"


def _variant_url(base_url: str, theme: str) -> str:
    """Hub URL carrying ``?theme=``."""
    return f"{base_url}/?theme={theme}"


def _fake_session_line() -> str:
    """One JSONL line for the fake session record the terminal label reads from.

    Session discovery keys off the *filename* (``<session_id>.jsonl``), but a
    single valid ``user`` line also makes the record show up in the session
    picker with a sensible first message, exactly like a real Claude transcript.
    """
    return json.dumps(
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": DEMO_OPENING_PROMPT,
            },
            "sessionId": DEMO_SESSION_ID,
            "timestamp": _DEMO_UPDATED_ISO,
        }
    )


def _write_fake_session(session_dir: Path) -> Path:
    """Write ``<session_dir>/<DEMO_SESSION_ID>.jsonl`` and return its path.

    Written *before* the page loads, so the id the browser resumes is already a
    session the hub can see on disk: it then confirms that exact id back rather
    than treating the resume as ambiguous. Filename stem equals
    :data:`DEMO_SESSION_ID` so the active session matches the seeded artifacts'
    ``session_id``.
    """
    session_dir.mkdir(parents=True, exist_ok=True)
    path = session_dir / f"{DEMO_SESSION_ID}.jsonl"
    path.write_text(_fake_session_line() + "\n", encoding="utf-8")
    return path


def _wait_for_resumed_session(page, agent: str, *, variant: str) -> None:
    """Block until the resumed demo session is shown on the Agent tile's surface.

    The terminal waits for :data:`TRANSCRIPT_SENTINEL` in
    ``.xterm-rows`` (xterm's DOM renderer keeps the text there; its appearance
    implies the PTY spawned), then for ``#terminal-label``'s
    ``data-session-id`` to start with ``DEMO_SESSION_ID[:8]``, the proof that
    the hub confirmed the id this harness asked it to resume (the label's text
    is always ``Agent``; terminal.js carries the id in that attribute).

    The chat waits once, for its replay of :data:`DEMO_OPENING_PROMPT`. It never
    connects the terminal, so neither ``.xterm-rows`` nor ``#terminal-label`` moves there. The chat replays
    the transcript of the key it resumed, and only ``DEMO_SESSION_ID``'s record
    carries that line, so this one wait proves both the transcript and the id.

    Args:
        page: The Playwright page showing the hub.
        agent: The Agent tile's surface: ``"chat"`` or ``"terminal"``.
        variant: The variant being captured, named in the error.

    Raises:
        RuntimeError: The session did not appear within :data:`_NAV_TIMEOUT_MS`.
    """
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    view = "operator chat" if agent == "chat" else "terminal"
    try:
        if agent == "chat":
            page.wait_for_function(
                "(p) => Array.from(document.querySelectorAll("
                "'.op-messages .op-entry.operator > .op-bubble'))"
                ".some((b) => (b.textContent || '').trim() === p)",
                arg=DEMO_OPENING_PROMPT,
                timeout=_NAV_TIMEOUT_MS,
            )
        else:
            page.wait_for_function(
                "(s) => { const r = document.querySelector('.xterm-rows');"
                " return !!r && (r.textContent || '').includes(s); }",
                arg=TRANSCRIPT_SENTINEL,
                timeout=_NAV_TIMEOUT_MS,
            )
            page.wait_for_function(
                "(h) => { const l = document.getElementById('terminal-label');"
                " return !!l && (l.dataset.sessionId || '').startsWith(h); }",
                arg=DEMO_SESSION_ID[:8],
                timeout=_NAV_TIMEOUT_MS,
            )
    except PlaywrightTimeoutError as exc:
        raise RuntimeError(
            f"hub {variant}: the resumed session did not appear in the {view} within "
            f"{_NAV_TIMEOUT_MS // 1000} s; no image was written."
        ) from exc


#: The demo plot's row in the hub sidebar's session tree. The shell owns the
#: tree, and a row click shows that artifact in the artifacts tile (opening
#: the tile when it is not on screen).
_PLOT_ROW_SELECTOR = f'#sidebar-session-tree .osprey-list-row[data-id="{DEMO_PLOT_ARTIFACT_ID}"]'

#: One poll of :func:`open_tree_to_row`: true once the artifact's row is in
#: the tree, else one closed node opened (a form group, then a session's
#: disclosure). A row exists only under an open session and an
#: open form group, and both start closed.
OPEN_TREE_TO_ROW_JS = """(id) => {
  const tree = document.querySelector('#sidebar-session-tree');
  if (!tree) return false;
  if (tree.querySelector(`.osprey-list-row[data-id="${CSS.escape(id)}"]`)) return true;
  const closed = tree.querySelector('[data-group-head][aria-expanded="false"]')
    ?? tree.querySelector('.osprey-tree-session[aria-expanded="false"] [data-tree-disc]');
  closed?.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  return false;
}"""


def open_tree_to_row(page: Any, artifact_id: str, *, timeout_ms: int = 30_000) -> None:
    """Open the session tree until ``artifact_id``'s row is rendered.

    Raises:
        playwright.sync_api.TimeoutError: The row never appeared.
    """
    page.wait_for_function(OPEN_TREE_TO_ROW_JS, arg=artifact_id, timeout=timeout_ms, polling=250)


#: The preview iframe the embedded artifacts viewer renders the shown plot
#: into. Embedded, the gallery is a viewer of one artifact, and
#: ``artifactViewportHtml`` renders a ``plot_html`` artifact as
#: ``iframe.preview-iframe-light`` inside ``#preview-content``.
_PLOT_FRAME_SELECTOR = "#preview-content iframe.preview-iframe-light"


def _wait_for_plot_drawn(page, *, variant: str, moment: str) -> None:
    """Block until the beam-current plot is drawn and revealed in the viewer.

    This is a precondition for the shot, not a best-effort pause. The wait is for
    the ``visible`` state because ``attached`` is already true for markup that
    Plotly has not drawn, and ``visible`` stays false while the artifacts server
    keeps the chart hidden.

    Args:
        page: The Playwright page showing the hub.
        variant: The variant being captured, named in the error.
        moment: When the check runs, named in the error.

    Raises:
        RuntimeError: The plot did not draw within :data:`_PLOT_DRAWN_MS`.
    """
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    panel = page.frame_locator('iframe.panel-iframe[data-panel-id="artifacts"]')
    try:
        panel.frame_locator(_PLOT_FRAME_SELECTOR).locator(_PLOT_DRAWN_SELECTOR).first.wait_for(
            state="visible", timeout=_PLOT_DRAWN_MS
        )
    except PlaywrightTimeoutError as exc:
        raise RuntimeError(
            f"hub {variant}: the beam-current plot did not draw {moment} within "
            f"{_PLOT_DRAWN_MS // 1000} s; no image was written."
        ) from exc


def _assert_fits_columns(fitted_cols: int) -> None:
    """Fail the run if the transcript would wrap at ``fitted_cols`` columns.

    The terminal card is narrow (~370px); a transcript line wider than the
    terminal's fitted column count wraps and breaks the mockup-faithful layout,
    so this raises rather than silently producing a wrong-looking screenshot.
    """
    widest = longest_transcript_line_width()
    if widest > fitted_cols:
        raise RuntimeError(
            f"Demo transcript is {widest} columns wide but the terminal card fits "
            f"only {fitted_cols}; it will wrap. Shorten docs/screenshots/demo_transcript.txt."
        )


#: The window seam ``terminal.js`` publishes ``getTerminalDimensions()`` on.
#: Deliberately a global rather than a DOM readout: the terminal size is a bar
#: ITEM now, so it can be moved, folded into the overflow menu or removed
#: entirely, and none of that changes the size xterm actually fitted to. Reading
#: it from the page's markup would make this guard depend on a layout choice.
TERMINAL_DIMS_SEAM = "window.__OSPREY_TERMINAL_DIMS__"


def _read_fitted_cols(page) -> int | None:
    """Read the terminal's fitted column count through the ``terminal.js`` seam.

    Returns the column count, or ``None`` when the terminal is not the visible
    surface so the wrap guard is skipped. On the chat surface the Agent tile hosts
    the operator CHAT (the xterm container is CSS-hidden), so ``.xterm`` measures
    zero wide and xterm reports its ``10×4`` zero-container fallback rather than a
    real fitted width — reading that as a fit would spuriously fail the guard.
    The terminal surface renders at its real (narrow) width and still enforces
    the guard, so the transcript width stays protected where it is actually shown.

    ``None`` and a number are not interchangeable here and the caller acts on the
    difference: a number runs :func:`_assert_fits_columns`, ``None`` skips it. A
    reader that answered ``None`` on every path would therefore turn the wrap
    guard off without failing anything, which is the one failure mode this
    function must not have — hence the explicit ``cols`` validation on the way
    out rather than a bare ``.get()``.
    """
    try:
        page.wait_for_function(
            f"() => {{ const f = {TERMINAL_DIMS_SEAM};"
            " const d = typeof f === 'function' ? f() : null;"
            " return !!d && d.cols > 0; }",
            timeout=10_000,
        )
    except Exception:
        return None
    # A zero-width .xterm means the terminal isn't laid out as the visible surface
    # (the chat surface's hidden terminal); its dims are xterm's fallback, not a
    # real fit — skip the guard rather than measure a collapsed card.
    term_width = page.evaluate(
        "() => { const t = document.querySelector('.xterm');"
        " return t ? Math.round(t.getBoundingClientRect().width) : 0; }"
    )
    if not term_width:
        return None
    dims = page.evaluate(f"() => {TERMINAL_DIMS_SEAM}()")
    cols = dims.get("cols") if isinstance(dims, dict) else None
    return cols if isinstance(cols, int) and not isinstance(cols, bool) and cols > 0 else None


# ---------------------------------------------------------------------------
# Accent A/B override injection
# ---------------------------------------------------------------------------
#
# The final blue-vs-teal accent decision is deferred to the accent-decision-gate;
# ``--accents`` renders each variant under both candidates so a human can compare
# them side by side. The candidate hexes live ONLY here (docs/ is outside the
# hygiene scan's hardcoded-colour scope) — they are proposals to look at, not
# tokens. Each candidate is applied as a complete per-theme override of every
# ``/accent/``-namespaced custom property, injected into every frame so the hub
# chrome and the panel iframes recolour together.

#: Candidate accents, per captured theme: the solid accent hex plus its
#: on-accent foreground. ``blue`` is the current azure working accent; ``teal``
#: is the OSPREY brand teal drawn from core.json's teal family.
_ACCENT_CANDIDATES: dict[str, dict[str, dict[str, str]]] = {
    "blue": {
        "dark": {"accent": "#6e9fff", "on": "#111217"},
        "light": {"accent": "#1f62c4", "on": "#fafbfc"},
    },
    "teal": {
        "dark": {"accent": "#4fd1c5", "on": "#111217"},
        "light": {"accent": "#0d7377", "on": "#fafbfc"},
    },
}

#: Per-theme alpha for ``--border-accent`` (dark hairlines are fainter).
_THEME_BORDER_ALPHA: dict[str, float] = {"dark": 0.15, "light": 0.25}

#: Alpha steps of the ``--accent-tint-NN`` and ``--wt-accent-system-tint-NN``
#: composite ladders (NN is the alpha in hundredths).
_ACCENT_TINT_SUFFIXES = ("04", "06", "08", "10", "12", "20", "25", "30")
_ACCENT_SYSTEM_TINT_SUFFIXES = ("04",)

#: Alpha steps of the ``--accent-secondary-tint-NN`` ladder (its own steps, which
#: do not match the primary ladder above).
_ACCENT_SECONDARY_TINT_SUFFIXES = ("04", "06", "08", "12", "15", "25")

#: ``/accent/``-namespaced vars deliberately NOT overridden. ``--ansi-cursor-accent``
#: is a background-derived terminal cursor colour, not part of the accent family.
#:
#: The whole ``accent-secondary`` family is excluded for a different reason: it is a
#: separate hue role (the amber family that also carries status.warning, and DESY's
#: brand orange), not a shade of the primary accent this sheet A/B-swaps. Recolouring
#: it to the candidate would collapse two deliberately distinct roles into one hue and
#: drag the warning colour along with it. Listing the members explicitly keeps the
#: guard strict — a *new* secondary step still trips it and forces a fresh decision.
ACCENT_EXCLUSIONS = frozenset(
    {"--ansi-cursor-accent"}
    | {
        "--color-accent-secondary",
        "--color-accent-secondary-hover",
        "--color-accent-secondary-light",
    }
    | {f"--accent-secondary-tint-{s}" for s in _ACCENT_SECONDARY_TINT_SUFFIXES}
)

_ACCENT_VAR_RE = re.compile(r"--[a-z0-9-]*accent[a-z0-9-]*")


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    """Parse ``#rrggbb`` into an ``(r, g, b)`` int triple."""
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


def _accent_override_var_names() -> set[str]:
    """The exact set of custom-property names the override CSS assigns."""
    names = {"--color-accent", "--color-accent-light", "--color-on-accent", "--border-accent"}
    names |= {f"--accent-tint-{s}" for s in _ACCENT_TINT_SUFFIXES}
    names |= {f"--wt-accent-system-tint-{s}" for s in _ACCENT_SYSTEM_TINT_SUFFIXES}
    return names


def _accent_override_css(theme: str, accent: str) -> str:
    """Return a ``[data-theme]``-scoped override remapping every accent var.

    Solid vars take the candidate hex; the alpha composites (border + both tint
    ladders) are recomputed as ``rgba()`` of the candidate colour, preserving the
    original alphas. Scoped with ``:root[data-theme=…]`` so it outranks the base
    theme block regardless of stylesheet order.
    """
    spec = _ACCENT_CANDIDATES[accent][theme]
    r, g, b = _hex_to_rgb(spec["accent"])
    lines = [
        f"  --color-accent: {spec['accent']};",
        f"  --color-accent-light: {spec['accent']};",
        f"  --color-on-accent: {spec['on']};",
        f"  --border-accent: rgba({r}, {g}, {b}, {_THEME_BORDER_ALPHA[theme]});",
    ]
    lines.extend(
        f"  --accent-tint-{suffix}: rgba({r}, {g}, {b}, {int(suffix) / 100:.2f});"
        for suffix in _ACCENT_TINT_SUFFIXES
    )
    lines.extend(
        f"  --wt-accent-system-tint-{suffix}: rgba({r}, {g}, {b}, {int(suffix) / 100:.2f});"
        for suffix in _ACCENT_SYSTEM_TINT_SUFFIXES
    )
    body = "\n".join(lines)
    return f':root[data-theme="{theme}"] {{\n{body}\n}}'


def _tokens_css_text() -> str:
    """Read the generated design-system ``tokens.css`` (the accent source of truth)."""
    import osprey.interfaces.design_system as design_system

    path = Path(design_system.__file__).parent / "static" / "css" / "tokens.css"
    return path.read_text(encoding="utf-8")


def _assert_accent_map_covers_tokens() -> None:
    """Fail the run unless the override map accounts for every accent var in tokens.css.

    Enumerates the ``/accent/``-namespaced custom properties actually present in
    the generated ``tokens.css`` and asserts each is either overridden by the A/B
    map or explicitly excluded — so a token refactor that adds a new accent var
    can never silently ship a half-recoloured contact sheet. Also guards the
    reverse: an override key that no longer exists in tokens.css.
    """
    present = set(_ACCENT_VAR_RE.findall(_tokens_css_text()))
    overridden = _accent_override_var_names()
    unexpected = present - overridden - set(ACCENT_EXCLUSIONS)
    if unexpected:
        raise RuntimeError(
            "tokens.css has /accent/ var(s) the accent A/B map neither overrides nor "
            f"excludes: {sorted(unexpected)}. Extend _ACCENT_* or ACCENT_EXCLUSIONS."
        )
    missing = overridden - present
    if missing:
        raise RuntimeError(
            f"accent override map targets var(s) absent from tokens.css: {sorted(missing)}."
        )


def _inject_accent(page, theme: str, accent: str) -> None:
    """Inject the candidate accent override into every frame (hub + panels)."""
    css = _accent_override_css(theme, accent)
    for frame in page.frames:
        # about:blank / not-yet-navigated frames reject injection — harmless.
        with suppress(Exception):
            frame.add_style_tag(content=css)


def _effective_variants(accents: bool) -> list[tuple[str, str, str | None]]:
    """Expand :data:`VARIANTS` into (theme, agent, accent) rows.

    Without ``--accents`` each base variant is captured once (accent ``None``);
    with it, each is captured once per candidate in :data:`_ACCENT_CANDIDATES`,
    kept adjacent per base variant so the sheet reads as an A/B pair.
    """
    if not accents:
        return [(theme, agent, None) for theme, agent in VARIANTS]
    return [
        (theme, agent, candidate) for theme, agent in VARIANTS for candidate in _ACCENT_CANDIDATES
    ]


def _assert_all_variants_captured(captured: list[CapturedVariant], accents: bool) -> None:
    """Fail the run unless every expected variant produced a captured card.

    Two guards, so the sheet can never silently ship short:

    * Every ``(theme, agent, accent)`` row :func:`_effective_variants` asked for
      must appear in ``captured`` — catches a variant that was dropped or
      deduplicated between the capture loop and composition.
    * The captured ``(theme, agent)`` cells must cover the full
      :data:`_FULL_MATRIX` 2×2 — catches a ``VARIANTS`` regression that removes a
      theme or agent cell (e.g. the chat rows) before the loop runs. This runs
      unconditionally: the cell set collapses the accent axis away, so it holds
      in ``--accents`` mode too, where the first guard alone cannot catch the
      regression (both ``expected`` and ``got`` derive from ``VARIANTS`` and
      shrink in lockstep).
    """
    expected = set(_effective_variants(accents))
    got = {(cv.theme, cv.agent, cv.accent) for cv in captured}
    missing = expected - got
    if missing:
        raise RuntimeError(
            f"contact sheet is missing variant(s) {sorted(missing)}: captured "
            f"{len(captured)} of {len(expected)} expected."
        )
    absent = _FULL_MATRIX - {(cv.theme, cv.agent) for cv in captured}
    if absent:
        raise RuntimeError(
            "contact sheet must cover the full dark/light × chat/terminal 2×2; "
            f"missing cell(s) {sorted(absent)}. Restore them to VARIANTS."
        )


def _capture_variant(
    browser,
    hub: HermeticHub,
    theme: str,
    agent: str,
    out_dir: Path,
    accent: str | None = None,
) -> CapturedVariant:
    """Drive one theme/agent variant to a viewport PNG; return its metadata."""
    dest = out_dir / _variant_filename(theme, agent, accent)
    capture_hub_view(browser, hub, theme, agent, dest, accent=accent)
    return CapturedVariant(theme=theme, agent=agent, accent=accent, filename=dest.name)


def capture_hub_view(
    browser,
    hub: HermeticHub,
    theme: str,
    agent: str,
    dest: Path,
    *,
    accent: str | None = None,
    stage: str | None = None,
    element: str | None = None,
) -> None:
    """Drive the hermetic hub to one theme/agent view and write its PNG to *dest*.

    Args:
        browser: A Playwright browser.
        hub: The running :func:`hermetic_hub` stack.
        theme: The theme the page loads in.
        agent: The Agent tile's surface: ``"chat"``, or ``"terminal"``, which is
            seeded in sessionStorage so the page boots on it.
        dest: Where the viewport PNG is written.
        accent: An accent candidate to recolour the chrome with, or ``None``.
        stage: A :data:`STAGES` key the page is driven into before the shot.
        element: A selector to crop the shot to, at 2x like every element crop;
            ``None`` shoots the viewport.

    The view is shot only with its plot drawn; a plot that never draws raises
    :class:`RuntimeError` instead of writing *dest*. A resumed session that never
    appears in the active view raises :class:`RuntimeError` without writing *dest*,
    and so does a plot row that is not clickable.
    """
    # Publish the fake session BEFORE the page loads. The terminal's session id
    # has to be DEMO_SESSION_ID — the seeded artifacts are tagged with it and
    # the panels scope themselves to the active session — and the resume path
    # is what lets this harness choose it. With the record already on disk the
    # hub takes its trusted branch (the requested id was in the pre-spawn
    # snapshot) and confirms DEMO_SESSION_ID synchronously.
    _write_fake_session(hub.session_dir)

    variant = ", ".join(
        f"{name}={value}"
        for name, value in (
            ("theme", theme),
            ("agent", agent),
            ("accent", accent),
            ("stage", stage),
        )
        if value is not None
    )
    scale = {"device_scale_factor": 2} if element else {}
    page = browser.new_page(viewport=_TERMINAL_VIEWPORT, **scale)
    try:
        from osprey.interfaces._serving import authorize_browser_context

        # Every interface app here is gated by WebAuthMiddleware, which refuses
        # a bare page with 401 so it never renders. The apps are served
        # in-process (run_app_server), so the context can be authorized
        # directly with a session cookie the in-process gate accepts.
        authorize_browser_context(page.context)
        # Seeded browser storage, all about starting from a known state
        # on the fresh profile every capture runs on:
        #   * the onboarding tour, pre-dismissed — its invite card overlays
        #     the shell, and the sheet documents the shells, not onboarding;
        #   * the PTY session id, so initTerminal() connects mode=resume on
        #     DEMO_SESSION_ID instead of letting the hub mint a random one;
        #   * the Agent tile's surface, where the capture wants the terminal.
        page.add_init_script(
            "try { localStorage.setItem('osprey-tour-dismissed-v2', '1');"
            f" localStorage.setItem('osprey-pty-session', '{DEMO_SESSION_ID}') }} catch (e) {{}}"
        )
        if agent == "terminal":
            page.add_init_script(
                "try { sessionStorage.setItem('osprey-agent-surface', 'terminal') } catch (e) {}"
            )
        # Every capture resumes the same session id, so they share one pool
        # entry, and the hub hands a warm entry to a new page without re-running
        # its command, which would leave the page waiting for a replay that
        # already played. Emptying the pool while no page of this run is open
        # means the replay this page waits for was spawned for it. The POST names
        # the hub's own origin, as the page itself would, because the hub refuses
        # a state-changing request that carries none.
        response = page.request.post(
            f"{hub.base_url}/api/terminal/restart", headers={"Origin": hub.base_url}
        )
        if not response.ok:
            raise RuntimeError(
                f"hub {variant}: the hub refused to empty its terminal pool "
                f"(HTTP {response.status}); no image was written."
            )
        page.goto(
            _variant_url(hub.base_url, theme),
            wait_until="domcontentloaded",
            timeout=_NAV_TIMEOUT_MS,
        )
        # Wait for the resumed demo session on whichever surface is showing.
        _wait_for_resumed_session(page, agent, variant=variant)

        # Guard against a transcript that wraps at the real fitted width.
        fitted_cols = _read_fitted_cols(page)
        if fitted_cols is not None:
            _assert_fits_columns(fitted_cols)

        # Reveal the beam-current plot so every variant shows a real Plotly
        # figure: a click on its row in the hub sidebar's session tree shows
        # it in the artifacts tile, in either view. The row carries the
        # artifact's stable ``data-id``.
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        try:
            open_tree_to_row(page, DEMO_PLOT_ARTIFACT_ID, timeout_ms=_NAV_TIMEOUT_MS)
            page.locator(_PLOT_ROW_SELECTOR).first.click(timeout=_NAV_TIMEOUT_MS)
        except PlaywrightTimeoutError as exc:
            raise RuntimeError(
                f"hub {variant}: the plot row was not clickable within "
                f"{_NAV_TIMEOUT_MS // 1000} s; no image was written."
            ) from exc

        _wait_for_plot_drawn(page, variant=variant, moment="after its row was clicked")

        # Recolour the chrome for this accent candidate (all frames now exist).
        if accent is not None:
            _inject_accent(page, theme, accent)

        if stage is not None:
            STAGES[stage].run(page)

        page.wait_for_timeout(_SETTLE_MS)
        # The accent, the stage and the settle may re-lay-out the page, so the
        # plot is checked again where the shot is taken.
        _wait_for_plot_drawn(page, variant=variant, moment="before the shot")

        png = page.locator(element).screenshot() if element else page.screenshot()
        dest.write_bytes(png)
    finally:
        page.close()


# ---------------------------------------------------------------------------
# Per-subpanel sections
# ---------------------------------------------------------------------------
#
# Every supported subpanel is captured standalone in dark and light, one section
# per panel, using the same hermetic
# app-boot approach as the visual-regression suite: each panel is a real
# FastAPI app served by ``run_app_server``; with no live backend behind it,
# each renders its genuine (stable) shell state. The hub section above stays
# the seeded, transcript-driven showcase.


class PanelSurface(NamedTuple):
    """One standalone subpanel captured as its own section."""

    id: str
    title: str
    path: str  # request path, may carry a fixed query (e.g. embedded=true)
    boot: str  # key into _PANEL_BOOTS
    wait_selector: str | None = None


#: Boot one hermetic app per surface family. Each callable takes the seeded
#: workspace and returns a context manager yielding the server's base URL.
def _boot_ariel(_workspace: Path):
    from osprey.interfaces._serving import run_app_server
    from osprey.interfaces.ariel.app import create_app

    # No config passed: the app degrades to its DB-less mode (UI renders,
    # search disabled) — deterministic without a live Postgres.
    return run_app_server(create_app())


def _boot_channel_finder(workspace: Path):
    from osprey.interfaces._serving import run_app_server
    from osprey.interfaces.channel_finder.app import create_app

    return run_app_server(create_app(project_cwd=str(workspace)))


def _boot_okf(workspace: Path):
    from osprey.interfaces._serving import run_app_server
    from osprey.interfaces.okf_panel.app import create_app

    return run_app_server(create_app(str(workspace / "knowledge")))


def _boot_dispatch_dashboard(_workspace: Path):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles

    import osprey.interfaces.design_system as design_system_pkg
    from osprey.dispatch.dashboard import render_dashboard_html
    from osprey.interfaces._serving import run_app_server

    # The dashboard is rendered HTML mounted into the event-dispatcher server
    # in production; stand up the same minimal wrapper the visual suite uses.
    app = FastAPI()
    static_dir = Path(design_system_pkg.__file__).parent / "static"
    app.mount("/design-system", StaticFiles(directory=static_dir), name="design-system")

    @app.get("/", response_class=HTMLResponse)
    async def root() -> str:
        return str(render_dashboard_html(facility_name="Demo Facility", channel_strip_prefix="SR:"))

    return run_app_server(app)


def _boot_bluesky_web(_workspace: Path):
    from osprey.interfaces._serving import run_app_server
    from osprey.interfaces.bluesky_web.app import app as bluesky_web_app

    return run_app_server(bluesky_web_app)


_PANEL_BOOTS = {
    "ariel": _boot_ariel,
    "channel_finder": _boot_channel_finder,
    "okf": _boot_okf,
    "dispatch": _boot_dispatch_dashboard,
    "bluesky": _boot_bluesky_web,
}

#: The supported subpanels, in sheet order. Every surface is captured with
#: ``embedded=true`` (see :func:`_capture_panel_variant`) — the exact URL shape
#: the hub's panel-manager gives its iframes — so each card shows the panel as
#: the terminal actually presents it, not its standalone chrome.
PANEL_SURFACES: list[PanelSurface] = [
    PanelSurface("ariel", "ARIEL — logbook search", "/", "ariel"),
    PanelSurface("channels", "Channels — channel finder", "/", "channel_finder"),
    PanelSurface("knowledge", "Knowledge — OKF browser", "/", "okf", wait_selector="#tree"),
    PanelSurface("events", "Events — dispatch dashboard", "/", "dispatch"),
    PanelSurface(
        "bluesky",
        "Bluesky — scan plans, queue & run results",
        "/bluesky/",
        "bluesky",
        wait_selector="#plan-tree",
    ),
]


def _capture_panel_variant(
    browser,
    base_url: str,
    surface: PanelSurface,
    theme: str,
    out_dir: Path,
) -> CapturedVariant:
    """Capture one subpanel surface in one theme.

    The query string mirrors panel-manager.js's iframe URL construction
    (``embedded=true`` + ``theme``), so every card shows the panel
    exactly as the hub embeds it — same app, same chrome-stripped variant.
    """
    separator = "&" if "?" in surface.path else "?"
    url = f"{base_url}{surface.path}{separator}embedded=true&theme={theme}"

    page = browser.new_page(viewport=_TERMINAL_VIEWPORT)
    try:
        from osprey.interfaces._serving import authorize_browser_context

        # Every interface app here is gated by WebAuthMiddleware, which refuses
        # a bare page with 401 so it never renders. The apps are served
        # in-process (run_app_server), so the context can be authorized
        # directly with a session cookie the in-process gate accepts.
        authorize_browser_context(page.context)
        page.goto(url, wait_until="domcontentloaded", timeout=_NAV_TIMEOUT_MS)
        if surface.wait_selector:
            page.wait_for_selector(surface.wait_selector, state="attached", timeout=_NAV_TIMEOUT_MS)
        page.wait_for_timeout(_SETTLE_MS)

        applied_theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
        if applied_theme != theme:
            raise RuntimeError(
                f"panel {surface.id}: requested {theme} but page applied {applied_theme}"
            )

        png = page.screenshot()
        dest = out_dir / f"panel_{surface.id}_{theme}.png"
        dest.write_bytes(png)
        return CapturedVariant(
            theme=theme, agent=None, accent=None, filename=dest.name, surface=surface.id
        )
    finally:
        page.close()


def capture_panel_sections(out_dir: Path, browser) -> list[CapturedVariant]:
    """Capture every :data:`PANEL_SURFACES` entry in every theme; return cards.

    Boots one hermetic app per surface (surfaces sharing a boot key still get
    their own short-lived server — boots are cheap and isolation keeps a
    failure local), seeds the throwaway workspace the boots need, and asserts
    afterwards that every surface produced a card per theme.
    """
    captured: list[CapturedVariant] = []
    workspace = Path(tempfile.mkdtemp(prefix="osprey-panel-sheet-")).resolve()
    try:
        seed_demo_knowledge_bundle(workspace)
        for surface in PANEL_SURFACES:
            with _PANEL_BOOTS[surface.boot](workspace) as base_url:
                captured.extend(
                    _capture_panel_variant(browser, base_url, surface, theme, out_dir)
                    for theme in _PANEL_THEMES
                )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    for surface in PANEL_SURFACES:
        cells = {cv.theme for cv in captured if cv.surface == surface.id}
        missing = set(_PANEL_THEMES) - cells
        if missing:
            raise RuntimeError(
                f"panel section '{surface.id}' is missing cell(s) {sorted(missing)}."
            )
    return captured


def capture_contact_sheet(out_dir: Path, *, accents: bool = False) -> Path:
    """Capture every variant and compose the review sheet.

    Boots the hermetic stack once, shares a single headless browser across all
    variants, writes one viewport PNG per variant into ``out_dir``, then composes
    them into ``contact-sheet.html``. With ``accents`` each base variant is
    captured under both accent candidates (see :func:`_effective_variants`). The
    transcript width is pre-checked against the design budget before any browser
    launches, and re-checked against the real fitted column count per variant;
    ``accents`` additionally asserts the override map covers every accent var in
    the generated tokens.css. Returns the path to the composed sheet.
    """
    # Cheap pre-flight against the design budget, before booting anything.
    _assert_fits_columns(MAX_CARD_LINE_WIDTH)
    if accents:
        _assert_accent_map_covers_tokens()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from docs.screenshots.capture import chromium_context

    captured: list[CapturedVariant] = []
    with chromium_context() as browser:
        with hermetic_hub() as hub:
            for theme, agent, accent in _effective_variants(accents):
                captured.append(_capture_variant(browser, hub, theme, agent, out_dir, accent))
            # Transition-showcase extras (retro family) — appended after the
            # base matrix so the completeness assertion below stays a pure
            # statement about the required 2×2.
            for theme, agent in EXTRA_VARIANTS:
                captured.append(_capture_variant(browser, hub, theme, agent, out_dir))
        _assert_all_variants_captured(captured, accents)
        # Per-subpanel sections (accent A/B stays a hub-only concern).
        captured.extend(capture_panel_sections(out_dir, browser))
    return compose_contact_sheet(out_dir, captured)


# ---------------------------------------------------------------------------
# Contact-sheet composition
# ---------------------------------------------------------------------------

CONTACT_SHEET_NAME = "contact-sheet.html"


def _git_rev() -> str:
    """Short git revision of this checkout, or ``"unknown"`` if undeterminable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).parent),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _variant_label(cv: CapturedVariant) -> str:
    """Human variant name, e.g. ``"Dark · Chat · teal"`` (agent and accent optional)."""
    parts = [cv.theme.capitalize()]
    if cv.agent:
        parts.append(cv.agent.capitalize())
    if cv.accent:
        parts.append(cv.accent)
    return " · ".join(parts)


def _tab_label(surface_id: str, title: str) -> str:
    """Short tab-strip label for a surface: the part before the ``" — "`` dash."""
    if surface_id == "hub":
        return "Hub"
    return title.split(" — ", 1)[0]


def compose_contact_sheet(out_dir: Path, captured: list[CapturedVariant]) -> Path:
    """Write a single self-contained ``contact-sheet.html``; return its path.

    One TAB per surface (hub first, then each subpanel in :data:`PANEL_SURFACES`
    order), each tab holding that surface's card grid — click through the tab strip instead of scrolling a long page.
    The tabs are pure CSS (hidden radio inputs + labels), so the page stays fully
    self-contained (inline CSS, no JS, no external assets, sibling PNGs only) and
    theme-aware so it reads in light or dark. A header stamps the capture time
    and git revision for provenance.
    """
    out_dir = Path(out_dir)
    generated_utc = datetime.now(UTC).isoformat(timespec="seconds")
    git_rev = _git_rev()

    def _card(cv: CapturedVariant) -> str:
        return f"""      <figure class="card">
        <figcaption class="label">{html.escape(_variant_label(cv))}</figcaption>
        <a href="{html.escape(cv.filename)}" target="_blank" rel="noopener">
          <img src="{html.escape(cv.filename)}" alt="{html.escape(_variant_label(cv))}"
               loading="lazy" width="1280" height="800">
        </a>
      </figure>"""

    # Group cards per surface, in first-seen order (hub first, then each
    # subpanel in PANEL_SURFACES order — the capture loops guarantee this).
    section_titles = {"hub": "Web terminal — hub shell (seeded workspace)"}
    section_titles.update({s.id: s.title for s in PANEL_SURFACES})
    seen_order: list[str] = []
    by_surface: dict[str, list[CapturedVariant]] = {}
    for cv in captured:
        if cv.surface not in by_surface:
            seen_order.append(cv.surface)
            by_surface[cv.surface] = []
        by_surface[cv.surface].append(cv)

    radios: list[str] = []
    tabs: list[str] = []
    sections: list[str] = []
    tab_css: list[str] = []
    for index, surface_id in enumerate(seen_order):
        title = section_titles.get(surface_id, surface_id)
        checked = " checked" if index == 0 else ""
        radios.append(
            f'  <input class="tab-radio" type="radio" name="surface" '
            f'id="tab-{html.escape(surface_id)}"{checked}>'
        )
        tabs.append(
            f'    <label for="tab-{html.escape(surface_id)}">'
            f"{html.escape(_tab_label(surface_id, title))}</label>"
        )
        cards = "\n".join(_card(cv) for cv in by_surface[surface_id])
        sections.append(
            f"""  <section class="surface" id="sec-{html.escape(surface_id)}">
    <h2>{html.escape(title)}</h2>
    <div class="grid">
{cards}
    </div>
  </section>"""
        )
        # Per-surface tab wiring: show the checked surface, highlight its label.
        tab_css.append(
            f"#tab-{surface_id}:checked ~ #sec-{surface_id} {{ display: block; }}\n"
            f'#tab-{surface_id}:checked ~ .tabs label[for="tab-{surface_id}"] {{\n'
            f"  background: #1f62c4; border-color: #1f62c4; color: #fafbfc;\n"
            f"}}"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OSPREY Web Terminal — contact sheet</title>
<style>
  :root {{ color-scheme: light dark; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    background: #f4f5f5; color: #1a1c1f;
  }}
  header {{ margin-bottom: 16px; }}
  h1 {{ font-size: 18px; margin: 0 0 4px; }}
  .prov {{ font-size: 12px; opacity: 0.7; }}
  .tab-radio {{ position: absolute; opacity: 0; pointer-events: none; }}
  .tabs {{
    position: sticky; top: 0; z-index: 2;
    display: flex; flex-wrap: wrap; gap: 6px;
    padding: 8px 0 12px; background: #f4f5f5;
  }}
  .tabs label {{
    padding: 5px 14px; border-radius: 999px; cursor: pointer;
    font-size: 13px; font-weight: 600;
    background: #fafbfc; border: 1px solid #d8d9da;
  }}
  .tabs label:hover {{ border-color: #1f62c4; }}
  .surface {{ display: none; }}
  h2 {{
    font-size: 15px; margin: 4px 0 12px;
    padding-bottom: 6px; border-bottom: 1px solid #d8d9da;
  }}
  .grid {{
    display: grid; gap: 20px;
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  @media (max-width: 1100px) {{
    .grid {{ grid-template-columns: minmax(0, 1fr); }}
  }}
  .card {{
    margin: 0; padding: 12px; border-radius: 6px;
    background: #fafbfc; border: 1px solid #d8d9da;
  }}
  .label {{ font-weight: 600; margin-bottom: 8px; }}
  .card img {{
    display: block; width: 100%; height: auto;
    border-radius: 4px; border: 1px solid #d8d9da;
  }}
  {chr(10).join(tab_css)}
  @media (prefers-color-scheme: dark) {{
    body {{ background: #111217; color: #e6e7e8; }}
    .tabs {{ background: #111217; }}
    .tabs label {{ background: #181b1f; border-color: #2c3235; }}
    h2 {{ border-color: #2c3235; }}
    .card {{ background: #181b1f; border-color: #2c3235; }}
    .card img {{ border-color: #2c3235; }}
  }}
</style>
</head>
<body>
  <header>
    <h1>OSPREY Web Terminal — contact sheet</h1>
    <div class="prov">{len(captured)} variant(s) · captured {html.escape(generated_utc)} · rev {html.escape(git_rev)}</div>
  </header>
{chr(10).join(radios)}
  <nav class="tabs">
{chr(10).join(tabs)}
  </nav>
{chr(10).join(sections)}
</body>
</html>
"""
    path = out_dir / CONTACT_SHEET_NAME
    path.write_text(doc, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m docs.screenshots.contact_sheet --out DIR``."""
    import argparse

    from docs.screenshots.capture import ScreenshotSkip

    parser = argparse.ArgumentParser(
        prog="python -m docs.screenshots.contact_sheet",
        description="Capture the web-terminal redesign in every theme/agent variant.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Directory to write the per-variant PNGs and contact-sheet.html into.",
    )
    parser.add_argument(
        "--accents",
        action="store_true",
        help="Render each variant under both accent candidates (blue vs teal) for A/B review.",
    )
    args = parser.parse_args(argv)

    # Booting the real hub emits chatty INFO (config loads, watcher, etc.); keep
    # the CLI's own output readable.
    import logging

    logging.getLogger("osprey").setLevel(logging.WARNING)

    try:
        sheet = capture_contact_sheet(args.out, accents=args.accents)
    except ScreenshotSkip as exc:
        # Absent browser / runtime — a clean one-line notice, not a traceback.
        print(f"contact sheet skipped: {exc}", file=sys.stderr)
        return 1

    print(f"Contact sheet: {sheet.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
