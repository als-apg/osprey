"""Lay a deployment's seeded scenario sessions down into the hub's own stores.

A deploy that activates scenarios holding a ``sessions`` block writes their
resolved conversations to ``scenario-sessions.json`` in this identity's state
directory (:func:`osprey.simulation.apply.write_scenario_sessions`). The deploy
cannot write the stores those conversations belong in: transcripts, the session
ledger, the session meta, the transcript map and the artifact store are this
hub's, sited by its own app state. So the hub lays them down itself: at
startup, right after the ledger backfill and before it serves a request, and
on the first page of a session listing, which picks up an ``osprey sim apply``
made while the hub runs.

The seed file states the whole session history of the applied set. Every
session an earlier scenario laid down (marked by the ``scenario`` field of its
session meta) that the file does not list is removed first, through the same
steps as the operator's own delete; a session the operator started carries no
such mark and is never touched. A session that cannot be removed now, because
the Agent is on it or it runs, keeps the seed for a later pass.

The lay-down then only fills what is absent, which makes it safe to repeat: a
key interrupted part-way is completed by the next pass without duplicating a
row or an artifact, a transcript the operator has since extended is never
rewritten, and a seeded session the operator deleted is not laid down again.

A pass first takes the seed file by renaming it to a claimed name, so a file
the next apply writes meanwhile is read by the next pass, never deleted unread.
The claim goes once every key in it is complete; until then it is retried, and
a newer seed file replaces it.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey.interfaces.web_terminal import session_meta, transcript_map
from osprey.stores import session_ledger
from osprey_connectors.safety_file import atomic_replace

if TYPE_CHECKING:
    from osprey.stores.artifact_store import ArtifactStore

logger = logging.getLogger(__name__)

__all__ = ["LayDownReport", "lay_down_scenario_sessions", "seed_file_path"]

#: Keys of a seed-file session that :func:`from_dict` does not read.
_SESSION_EXTRA_KEYS = ("scenario", "key", "artifacts")

#: The CLI version authored lines claim when the deployment pins none.
_UNKNOWN_CLI_VERSION = "unknown"


@dataclass(frozen=True)
class LayDownReport:
    """What one lay-down did.

    Attributes:
        laid: Keys every store now holds completely.
        incomplete: Keys a step failed for; the claim stays for them.
        seed_removed: Whether the claimed seed was deleted.
        removed: Transcripts of an earlier scenario this pass removed.
        kept: Transcripts of an earlier scenario that could not be removed
            yet; the claim stays for them.
    """

    laid: tuple[str, ...] = field(default=())
    incomplete: tuple[str, ...] = field(default=())
    seed_removed: bool = False
    removed: tuple[str, ...] = field(default=())
    kept: tuple[str, ...] = field(default=())


#: One lay-down at a time: the startup's and a listing's may meet.
_LOCK = threading.Lock()

#: Appended to the seed file's name while a lay-down holds it.
CLAIMED_SUFFIX = ".claimed"


def seed_file_path() -> Path | None:
    """Where this identity's seed file lives, or ``None`` when no state dir resolves."""
    from osprey.simulation.apply import SCENARIO_SESSIONS_FILENAME

    state_dir = session_meta.ledger_state_dir()
    return None if state_dir is None else state_dir / SCENARIO_SESSIONS_FILENAME


def lay_down_scenario_sessions(app, store: ArtifactStore | None = None) -> LayDownReport:
    """Replace the scenario sessions with the seed file's, then delete it once all is complete.

    First every transcript an earlier scenario laid down that the file does not
    list is removed, as the operator's delete removes one. Then for each seeded
    session (key K) whose parts the operator has not deleted: author each part's transcript into the
    project's transcript directory when the file is absent, append one ledger
    row per part when the ledger holds none for K, mark each part's meta as
    seeded when unmarked, point K at its last part's transcript when it has
    several and the map holds nothing for K, and save each artifact the store
    does not already hold under its stated id.

    Args:
        app: The hub; ``app.state`` supplies the project cwd, the store root
            (``panel_status_root``), the config path, the meta and the map.
        store: The artifact store to save into; defaults to the one under
            ``app.state.panel_status_root``, built without a gallery launch.

    Returns:
        What was laid down. Never raises: every failure is logged and leaves the
        seed file for the next startup.
    """
    try:
        with _LOCK:
            return _lay_down(app, store)
    except Exception:
        logger.warning("The scenario-session lay-down failed", exc_info=True)
        return LayDownReport()


def _claim(seed: Path) -> Path | None:
    """Take the seed for this pass: the newest file, else a claim kept for a retry."""
    claimed = seed.with_name(seed.name + CLAIMED_SUFFIX)
    with contextlib.suppress(FileNotFoundError):
        os.replace(seed, claimed)
    return claimed if claimed.exists() else None


def _lay_down(app, store: ArtifactStore | None) -> LayDownReport:
    seed = seed_file_path()
    path = None if seed is None else _claim(seed)
    if path is None:
        return LayDownReport()
    try:
        document = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        logger.warning("The scenario-session seed file %s could not be read: %s", path, exc)
        return LayDownReport()
    sessions = document.get("sessions") if isinstance(document, dict) else None
    if not isinstance(sessions, list):
        logger.warning("The scenario-session seed file %s holds no sessions list", path)
        return LayDownReport()

    state_dir = path.parent
    if store is None:
        root = getattr(app.state, "panel_status_root", None)
        if root is not None:
            from osprey.stores.artifact_store import ArtifactStore

            store = ArtifactStore(workspace_root=Path(root), auto_launch=False)
    cli_version = _cli_version(app)

    listed = {
        part.get("transcript_id")
        for raw in sessions
        if isinstance(raw, dict)
        for part in raw.get("parts") or []
        if isinstance(part, dict)
    }
    removed, kept = _remove_earlier(app, listed)

    laid: list[str] = []
    incomplete: list[str] = []
    for index, raw in enumerate(sessions):
        key = raw.get("key") if isinstance(raw, dict) else None
        label = key if isinstance(key, str) and key else f"sessions[{index}]"
        try:
            _lay_down_session(app, raw, state_dir, store, cli_version)
        except Exception:
            logger.warning(
                "Scenario session %s from %s was not laid down completely",
                label,
                path,
                exc_info=True,
            )
            incomplete.append(label)
        else:
            laid.append(label)

    seed_removed = False
    if not incomplete and not kept:
        try:
            path.unlink(missing_ok=True)
            seed_removed = True
        except OSError:
            logger.warning("The laid-down seed file %s could not be removed", path, exc_info=True)
    if removed:
        logger.info("Removed %d session(s) an earlier scenario laid down", len(removed))
    if laid:
        logger.info("Laid down %d scenario session(s) from %s", len(laid), path)
    return LayDownReport(
        laid=tuple(laid),
        incomplete=tuple(incomplete),
        seed_removed=seed_removed,
        removed=tuple(removed),
        kept=tuple(kept),
    )


def _remove_earlier(app, listed: set[Any]) -> tuple[list[str], list[str]]:
    """Remove the scenario transcripts *listed* does not name: those removed, those kept."""
    from osprey.interfaces.web_terminal.routes.session import remove_seeded_session

    removed: list[str] = []
    kept: list[str] = []
    for tid in sorted(session_meta.scenario_ids(app) - listed):
        try:
            refusal = remove_seeded_session(app, tid)
        except Exception:
            logger.warning("Scenario session %s could not be removed", tid, exc_info=True)
            kept.append(tid)
            continue
        if refusal:
            logger.info("Scenario session %s is kept for now: %s", tid, refusal)
            kept.append(tid)
        else:
            removed.append(tid)
    return removed, kept


def _cli_version(app) -> str:
    """The agent CLI version authored lines claim: the deployment's pin, else ``unknown``."""
    config_path = getattr(app.state, "config_path", None)
    if config_path is None:
        return _UNKNOWN_CLI_VERSION
    try:
        from osprey.agent_runner.launcher import pinned_cli_version
        from osprey.interfaces.web_terminal.app import _load_claude_code_config

        return pinned_cli_version(_load_claude_code_config(config_path)) or _UNKNOWN_CLI_VERSION
    except Exception:
        logger.warning("The agent CLI pin could not be read", exc_info=True)
        return _UNKNOWN_CLI_VERSION


def _lay_down_session(
    app,
    raw: dict[str, Any],
    state_dir: Path,
    store: ArtifactStore | None,
    cli_version: str,
) -> None:
    """Fill every store for one seeded session; raise when any step did not land."""
    from osprey_facility.sessions import from_dict

    key = raw["key"]
    scenario = raw["scenario"]
    if not isinstance(key, str) or not key:
        raise ValueError(f"a seeded session needs a key, got {key!r}")
    parts_raw = raw["parts"]
    transcript_ids = [part["transcript_id"] for part in parts_raw]
    # Each id names a file under the transcript dir: only a canonical UUID may.
    for tid in transcript_ids:
        if not isinstance(tid, str) or str(uuid.UUID(tid)) != tid:
            raise ValueError(f"session {key}: transcript id {tid!r} is not a canonical UUID")
    plain = {k: v for k, v in raw.items() if k not in _SESSION_EXTRA_KEYS}
    plain["parts"] = [{k: v for k, v in p.items() if k != "transcript_id"} for p in parts_raw]
    resolved = from_dict(plain, prefix=f"session {key}")
    # A part the operator deleted stays deleted.
    deleted = session_meta.deleted_ids(app)
    parts = [
        (part, tid)
        for part, tid in zip(resolved.parts, transcript_ids, strict=True)
        if tid not in deleted
    ]
    if not parts:
        return
    transcript_ids = [tid for _, tid in parts]

    # 1. Transcripts, each written only when absent.
    cwd = getattr(app.state, "project_cwd", None)
    if not cwd:
        raise RuntimeError("the hub has no project directory to write transcripts for")
    from osprey.agent_runner.transcript_author import author_transcript
    from osprey.interfaces.web_terminal.session_discovery import SessionDiscovery

    sessions_dir = SessionDiscovery(cwd)._resolve_sessions_dir()
    for part, tid in parts:
        target = sessions_dir / f"{tid}.jsonl"
        if target.exists():
            continue
        lines = author_transcript(part, session_id=tid, cwd=str(cwd), cli_version=cli_version)
        _write_transcript(target, lines)

    # 2. Ledger rows, one per part, only when the ledger holds none for the key.
    held_keys = session_ledger.load(state_dir).keys()
    if key not in held_keys:
        rows = [(key, tid, part.turns[0].at if part.turns else resolved.at) for part, tid in parts]
        if not session_ledger.append_many(state_dir, rows):
            raise RuntimeError(f"the ledger rows of {key} could not be written")

    # 3. Meta, marked only when unmarked.
    for part, tid in parts:
        if session_meta.get(app, tid).get("scenario") is None:
            title = part.part.title or resolved.session.title
            session_meta.mark_seeded(app, tid, scenario, title)

    # 4. The map, for a key that moved past its first transcript.
    if len(transcript_ids) > 1 and key not in transcript_map._mapping(app):
        transcript_map.set(app, key, transcript_ids[-1])

    # 5. Artifacts, each saved only when its stated id is not yet held.
    artifacts = raw.get("artifacts") or []
    if not artifacts:
        return
    if store is None:
        raise RuntimeError(f"no artifact store to save the artifacts of {key} into")
    for artifact in artifacts:
        if artifact["transcript_id"] in deleted:
            continue
        if store.get_entry(artifact["entry_id"]) is not None:
            continue
        store.save_file(
            base64.b64decode(artifact["content_b64"]),
            artifact["filename"],
            artifact["artifact_type"],
            artifact["title"],
            mime_type=artifact["mime_type"],
            tool_source=artifact["tool_source"],
            metadata={"transcript_id": artifact["transcript_id"], "scenario": scenario},
            run_id="",
            origin="",
            session_id=key,
            kind=artifact.get("kind", ""),
            at=datetime.fromisoformat(artifact["at"]),
            entry_id=artifact["entry_id"],
        )


#: Read by the web terminal and its agent CLI under the same uid, as the CLI's own transcripts are.
_TRANSCRIPT_FILE_MODE = 0o600


def _write_transcript(target: Path, lines: list[dict[str, Any]]) -> None:
    """Write *lines* to *target* whole, its mtime set to the last line's time.

    Owner-only, as the agent CLI keeps its own transcripts.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(line) + "\n" for line in lines).encode("utf-8")
    atomic_replace(target, data, mode=_TRANSCRIPT_FILE_MODE, sync="best_effort")
    stamps = [line["timestamp"] for line in lines if isinstance(line.get("timestamp"), str)]
    if stamps:
        moment = datetime.fromisoformat(stamps[-1]).timestamp()
        os.utime(target, (moment, moment))
