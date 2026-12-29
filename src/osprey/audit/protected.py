"""Protected-set refusals, filed as audit entries in the agent record.

The ``setup_patch`` tool guards the framework the agent runs under: it refuses
a write aimed at a protected key in a patchable file. Every such refusal files
through this one funnel, and :mod:`osprey.audit.writer` records it as an
``audit`` entry in the acting identity's spool, so a refusal is filed under
the identity that made it and can be joined with every other decision that
identity took.

**The surface is the name an operator reads by**, which is why the spelling
lives here as a constant rather than as a literal at each site: two writers
that disagreed about it would split one question across two surfaces.

**Claiming the call.** The refusal *is* the decision on the operation the
caller asked for: the tool raises. It runs inside an outer audit layer (the
MCP middleware) that would otherwise file a second record for the same
decision, so it records through :func:`~osprey.audit.dedup.record_and_mark`
and the outer layer defers — see :mod:`osprey.audit.dedup` for why the marker
carries the decision itself.

The marker is only ever seen by a layer that awaited this call on the same
task; a recorder reached through a worker thread (a sync tool body) is
invisible to it, which is why the tool reaching this site is ``async def``.
:mod:`osprey.audit.dedup` states the rule.

**Nothing here may cost the refusal it records.** The writer swallows its own
errors, and the lazy imports below are wrapped for the same reason: an
unwritable audit zone, or an import that failed, must degrade the trail rather
than turn a refusal into a crash that reads like the gate malfunctioned.
"""

from __future__ import annotations

from osprey.audit import posture
from osprey_connectors.logger import get_logger

logger = get_logger("protected_write_audit")

__all__ = [
    "MAX_CHANNEL_CHARS",
    "PROTECTED_SURFACES",
    "SURFACE_SETUP_PATCH",
    "record_protected_refusal",
]

#: The ``setup_patch`` MCP tool, refusing a protected key in a patchable file.
SURFACE_SETUP_PATCH = "setup_patch"

#: Every surface that files here. Documentation and a test's roster, not a
#: gate — the writer accepts any surface, and another writer should be added
#: here rather than kept out of the vocabulary an operator reads.
PROTECTED_SURFACES: tuple[str, ...] = (SURFACE_SETUP_PATCH,)

#: The posture vocabulary and its readers are :mod:`osprey.audit.posture`'s;
#: the names are re-exported here because ``tests/audit/test_two_key_fixture.py``
#: pins them through this module.
POSTURE_ENV_VAR = posture.POSTURE_ENV_VAR
POSTURE_SOURCE_ENV_VAR = posture.POSTURE_SOURCE_ENV_VAR
POSTURE_SESSION_ENV_VAR = posture.POSTURE_SESSION_ENV_VAR
SANDBOX_MODE = posture.SANDBOX_MODE
POSTURE_SANDBOX = posture.POSTURE_SANDBOX
POSTURE_WRITES = posture.POSTURE_WRITES

#: Characters of the owning channel kept inside ``detail``. The channel is a
#: human phrase ("the build profile this project was rendered from"), and the
#: bound is here rather than left to the envelope's silent ``detail``
#: truncation so that a long channel cannot push the target file out of the
#: record it shares.
MAX_CHANNEL_CHARS = 200

#: Where the refused target is named inside ``detail``. The envelope's
#: top-level ``subject`` is what was protected — the dotted key, or the path
#: when the whole file is the target — so the file the write was aimed at and
#: the channel that owns it ride along beside it.
TARGET_KEY = "target"
CHANNEL_KEY = "channel"


def _detail(target_file: str, channel: str) -> str:
    """The supplementary context one refusal carries: what, and whose.

    ``target=`` first so that the bounded channel — the field that can be a
    sentence — cannot crowd it out.
    """
    channel_text = channel[:MAX_CHANNEL_CHARS] if channel else ""
    return f"{TARGET_KEY}={target_file} {CHANNEL_KEY}={channel_text}"


def record_protected_refusal(
    *,
    surface: str,
    target_file: str,
    key_or_path: str,
    channel: str,
    reason: str,
) -> str | None:
    """File one protected-set refusal. Returns its ``entry_id``, or ``None``.

    Args:
        surface: Which writer refused — one of :data:`PROTECTED_SURFACES`.
        target_file: The file the write was aimed at, as the caller names it.
        key_or_path: What inside it was protected — a dotted config key, or the
            project-relative path when the whole file is the target. This is
            the record's ``subject``.
        channel: The channel that owns the target, named the same way the
            refusal message names it, so the record and the message agree.
        reason: Short machine-ish reason (``protected_key``).

    Returns:
        The ``entry_id`` of the record, or ``None`` when it was not durably
        stored. Callers do not branch on it; a test can tell "wrote" from "gave
        up quietly" without reading the record.

    Never raises: see the module docstring.
    """
    try:
        from osprey.audit import dedup
        from osprey.audit.envelope import DECISION_REFUSED

        fields = {
            "surface": surface,
            "posture": posture.posture(),
            "posture_source": posture.posture_source(),
            "session": posture.posture_session(),
            "subject": key_or_path,
            "detail": _detail(target_file, channel),
        }
        return dedup.record_and_mark(decision=DECISION_REFUSED, reason=reason, **fields)
    except Exception:
        logger.warning("Could not record a protected-write refusal", exc_info=True)
        return None
