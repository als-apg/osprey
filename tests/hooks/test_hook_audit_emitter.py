"""The hook half of the agent record's audit entries.

A hook is a fresh ``python3`` process with no ``osprey`` on its path, so it
cannot call :mod:`osprey.audit.writer` or :mod:`osprey.agent_record.writer`. It
reimplements the minimal subset of both instead — which is exactly the drift
risk this file exists to pin: the schema tests below assert the emitter's field
set, bounds, closed sets and timestamp format against
:class:`osprey.audit.envelope.AuditEnvelope`, and its spool constants, off
switch, segment protocol and line bytes against
:mod:`osprey.agent_record.contract` and :mod:`osprey.agent_record.writer`,
importing osprey *in the test only*. A hook-written segment is consumed through
the real spool consumer, so a line the record would refuse fails here rather
than in a deployment's health report.

The behavioural half runs the hooks the way Claude Code does — as subprocesses
over stdin/stdout — with a runner local to this file rather than the shared
``hook_runner`` fixture, because the audit markers
(``OSPREY_TERMINAL_USER``, ``OSPREY_POSTURE_SOURCE``, ...) are deliberately
absent from ``conftest``'s curated environment and this file owns none of it.
"""

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from osprey.audit import envelope as osprey_envelope
from osprey_connectors_tests._harness import pin_identity, write_control_context

from .conftest import HOOKS_DIR, import_hook

# --------------------------------------------------------------------------
# Local subprocess runner
# --------------------------------------------------------------------------

#: The environment a hook subprocess starts from here. Deliberately built up
#: from nothing rather than copied from ``os.environ``: an audit record is a
#: function of the marker variables, and a leaked one from the developer's own
#: session would make a record read correct for the wrong reason.
_BASE_VARS = ("PATH", "PYTHONPATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG")


def run_hook(hook_name, payload, env=None, cwd=None):
    """Run a hook script over stdin/stdout; return ``(rc, stdout, stderr)``."""
    child_env = {name: os.environ[name] for name in _BASE_VARS if name in os.environ}
    child_env.update(env or {})
    return subprocess.run(
        [sys.executable, str(HOOKS_DIR / hook_name)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=child_env,
        cwd=str(cwd) if cwd else None,
        timeout=120,
    )


def _switch_on_for_alice(repo, monkeypatch):
    """Write alice's switch-on record where :func:`project_env`'s hook child reads it.

    The write verdict allows nothing without one, so a call that should reach the
    approval prompt, or pass, would otherwise defer or deny as ``switch_off``.
    """
    pin_identity(monkeypatch, "alice")
    write_control_context(repo / "var" / "agent_data", target="va", switch={"va": "on"})


def decision_of(result):
    """The ``permissionDecision`` a hook run put on stdout, or ``None``."""
    for line in reversed(result.stdout.strip().split("\n")):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)["hookSpecificOutput"]["permissionDecision"]
            except Exception:
                continue
    return None


def spool_dir(root, actor):
    """*actor*'s own spool directory under *root*, when no launcher names one."""
    return Path(root) / "var" / "spool" / actor


def segments(directory, suffix=".sealed"):
    """The segments in *directory* with *suffix*, oldest first."""
    from osprey.agent_record.contract import parse_segment_name

    found = []
    for path in Path(directory).glob(f"*{suffix}"):
        name = parse_segment_name(path.name)
        assert name is not None, f"{path.name} is not a segment name"
        found.append((name.start_ns, path))
    return [path for _, path in sorted(found)]


def spool_lines(directory):
    """Every line of every sealed segment in *directory*, parsed, oldest first."""
    return [
        json.loads(line)
        for path in segments(directory)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class Ledger:
    """One hook surface's entries in one spool directory."""

    def __init__(self, directory, surface):
        self.directory = Path(directory)
        self.surface = surface

    def lines(self):
        if not self.directory.is_dir():
            return []
        return [
            line for line in spool_lines(self.directory) if line["body"]["surface"] == self.surface
        ]

    def exists(self):
        return bool(self.lines())

    def read_text(self):
        return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in self.lines())


def ledger(root, actor, surface):
    """*surface*'s entries in *actor*'s spool directory under *root*."""
    return Ledger(spool_dir(root, actor), surface)


def records(ledger_):
    """The audit bodies a :class:`Ledger` holds, oldest first."""
    return [line["body"] for line in ledger_.lines()]


def located(root, entry_id):
    """``(segment, line)`` for the entry *entry_id* under *root*'s spool zone."""
    assert entry_id, "emit_audit stored nothing"
    for path in Path(root, "var", "spool").glob("*/*.sealed"):
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = json.loads(raw)
            if line["entry_id"] == entry_id:
                return path, line
    raise AssertionError(f"entry {entry_id} is not in a sealed segment under {root}")


def body_of(root, entry_id):
    """The audit body of the entry *entry_id* under *root*."""
    return located(root, entry_id)[1]["body"]


@pytest.fixture
def repo(tmp_path):
    """A deployment repo root a hook resolves through ``get_repo_root``."""
    (tmp_path / "profile.yml").write_text("name: audit-emitter-test\n")
    return tmp_path


@pytest.fixture
def project_env(repo):
    """Environment putting a hook subprocess inside :func:`repo`, as ``alice``.

    The agent-data root is stamped, at a path nothing writes to. Unstamped,
    ``osprey_writes_check`` refuses every call before it consults the config —
    ``posture_unknown``, which is right for a process that guessed a directory
    and found no control-context record there, and which would make the deny
    records below say ``posture`` no matter what the deployment's config said.
    The refusals this module is about are the ones the config and the execution
    mode decide, so the stamp puts the hook past that gate.
    """
    return {
        "CLAUDE_PROJECT_DIR": str(repo),
        "OSPREY_TERMINAL_USER": "alice",
        "OSPREY_AGENT_DATA_ROOT": str(repo / "var" / "agent_data"),
    }


@pytest.fixture
def emitter():
    """The hook logging module, imported in-process for its helpers."""
    return import_hook("osprey_hook_log")


@pytest.fixture(autouse=True)
def _spool_named_by_the_repo(monkeypatch):
    """Exercise the emitter's own directory derivation unless a test names one.

    The suite-wide spool zone points ``OSPREY_SPOOL_DIR`` at a directory of its
    own; the routing below is about what the hook derives when no launcher says,
    so the variable is cleared here and set again only by the tests about it.
    The off switch is cleared for the same reason: a record must be written.
    """
    monkeypatch.delenv("OSPREY_SPOOL_DIR", raising=False)
    monkeypatch.delenv("OSPREY_AGENT_RECORD_OFF", raising=False)


# --------------------------------------------------------------------------
# Schema parity with the envelope the rest of Osprey emits
# --------------------------------------------------------------------------


class TestSchemaParity:
    """The hook record and the writer record are one format, pinned both ways."""

    def test_required_fields_match_the_envelope(self, emitter):
        assert emitter.AUDIT_REQUIRED_FIELDS == osprey_envelope.AuditEnvelope.REQUIRED_FIELDS

    def test_posture_sources_are_the_envelopes_closed_set(self, emitter):
        assert emitter.AUDIT_POSTURE_SOURCES == osprey_envelope.POSTURE_SOURCES

    def test_process_is_spelled_as_the_envelope_spells_it(self, emitter):
        assert emitter.POSTURE_SOURCE_PROCESS == osprey_envelope.POSTURE_SOURCE_PROCESS

    def test_refused_is_spelled_as_the_envelope_spells_it(self, emitter):
        assert emitter.AUDIT_DECISION_REFUSED == osprey_envelope.DECISION_REFUSED

    def test_an_asks_answers_are_spelled_as_the_envelope_spells_them(self, emitter):
        assert emitter.AUDIT_DECISION_APPROVED == osprey_envelope.DECISION_APPROVED
        assert emitter.AUDIT_DECISION_DENIED == osprey_envelope.DECISION_DENIED

    def test_field_bounds_match_the_envelope(self, emitter):
        assert emitter.AUDIT_MAX_FIELD_CHARS == osprey_envelope.MAX_FIELD_CHARS
        assert emitter.AUDIT_MAX_DETAIL_CHARS == osprey_envelope.MAX_DETAIL_CHARS

    def test_the_append_bound_matches_the_writers(self, emitter):
        """The per-field bounds do NOT imply this one.

        Six 256-character identifiers plus a 1024-character ``detail`` encode
        to roughly 2.4 KB, so a hook that applied only the field bounds would
        emit bodies past the size the audit writer holds every other entry to.
        """
        from osprey.audit import writer as osprey_writer

        assert emitter.AUDIT_MAX_RECORD_BYTES == osprey_writer.MAX_RECORD_BYTES

    def test_the_dropped_detail_marker_is_the_writers(self, emitter):
        """One marker, so a reader greps one string across both halves."""
        from osprey.audit import writer as osprey_writer

        assert emitter.AUDIT_DETAIL_DROPPED == osprey_writer.DETAIL_DROPPED

    def test_the_posture_env_spellings_match_the_frameworks(self, emitter):
        """The hook is the one recorder that cannot import these names.

        Every other in-process recorder is pinned symbol-to-symbol. Without
        this, renaming ``OSPREY_POSTURE_SESSION`` framework-side (where the
        spawn sites and ``posture.py`` are mutually pinned and would move
        together, staying green) leaves every hook record carrying
        ``session: null`` — the join key gone for the whole hook surface.
        """
        from osprey.audit import posture as osprey_posture

        assert emitter.POSTURE_SOURCE_ENV == osprey_posture.POSTURE_SOURCE_ENV_VAR
        assert emitter.POSTURE_SESSION_ENV == osprey_posture.POSTURE_SESSION_ENV_VAR
        assert emitter.EXECUTION_MODE_ENV == osprey_posture.POSTURE_ENV_VAR

    def test_spool_relpath_matches_the_frameworks(self, emitter):
        from osprey.utils.workspace import SPOOL_DIR_RELPATH

        assert emitter.SPOOL_DIR_RELPATH == SPOOL_DIR_RELPATH

    def test_a_record_carries_exactly_the_envelopes_keys_in_order(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_POSTURE_SOURCE", "spawn")
        monkeypatch.setenv("OSPREY_POSTURE_SESSION", "sess-1")
        entry_id = emitter.emit_audit(
            "writes-check",
            {"tool_name": "mcp__controls__channel_write"},
            decision="refused",
            subject="mcp__controls__channel_write",
            reason="posture",
            detail="server=bluesky",
        )
        emitted = body_of(repo, entry_id)

        reference = osprey_envelope.AuditEnvelope(
            surface="hook_writes_check",
            actor="alice",
            posture="writes",
            posture_source="spawn",
            session="sess-1",
            subject="mcp__controls__channel_write",
            decision="refused",
            reason="posture",
            detail="server=bluesky",
            ts=emitted["ts"],
        ).to_dict()

        assert list(emitted) == list(reference)
        assert emitted == reference

    def test_a_record_without_detail_omits_the_key_like_the_envelope(
        self, emitter, repo, monkeypatch
    ):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits",
            {"tool_name": "mcp__controls__channel_write"},
            decision="refused",
            subject="mcp__controls__channel_write",
            reason="limits_violation",
        )
        emitted = body_of(repo, entry_id)
        assert "detail" not in emitted
        assert list(emitted) == ["ts", *osprey_envelope.AuditEnvelope.REQUIRED_FIELDS]

    def test_the_timestamp_is_the_envelopes_format(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        stamp = body_of(repo, entry_id)["ts"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", stamp)
        reference = osprey_envelope.utc_timestamp()
        assert len(stamp) == len(reference)

    def test_the_tool_use_id_comes_from_the_hook_input(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits",
            {"tool_name": "t", "tool_use_id": "toolu_hook1"},
            decision="refused",
            subject="t",
            reason="limits_violation",
            detail="x=1",
        )
        emitted = body_of(repo, entry_id)
        assert emitted["tool_use_id"] == "toolu_hook1"
        reference = osprey_envelope.AuditEnvelope(
            surface="hook_limits",
            actor="alice",
            posture=emitted["posture"],
            posture_source=emitted["posture_source"],
            session=emitted["session"],
            subject="t",
            decision="refused",
            reason="limits_violation",
            detail="x=1",
            tool_use_id="toolu_hook1",
            ts=emitted["ts"],
        ).to_dict()
        assert list(emitted) == list(reference)

    def test_an_explicit_tool_use_id_wins(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits",
            {"tool_use_id": "toolu_input"},
            decision="refused",
            subject="t",
            reason="r",
            tool_use_id="toolu_explicit",
        )
        assert body_of(repo, entry_id)["tool_use_id"] == "toolu_explicit"

    @pytest.mark.parametrize("bad", ["", "a/b", "x" * 129, 42, "../x"])
    def test_a_malformed_tool_use_id_is_dropped(self, emitter, repo, monkeypatch, bad):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits", {"tool_use_id": bad}, decision="refused", subject="t", reason="r"
        )
        assert "tool_use_id" not in body_of(repo, entry_id)

    def test_the_tool_use_id_shape_is_the_frameworks(self, emitter):
        from osprey.audit import call as osprey_call

        assert emitter._AUDIT_TOOL_USE_ID.pattern == osprey_call._TOOL_USE_ID.pattern


# --------------------------------------------------------------------------
# Routing: identity, surface, path
# --------------------------------------------------------------------------


class TestRouting:
    """Where a record lands, and under whose name."""

    def test_the_terminal_user_wins_the_ladder(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        monkeypatch.setenv("OSPREY_AUDIT_IDENTITY", "dispatch")
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert located(repo, entry_id)[0].parent == spool_dir(repo, "alice")
        assert body_of(repo, entry_id)["actor"] == "alice"

    def test_the_audit_identity_is_the_second_rung(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.delenv("OSPREY_TERMINAL_USER", raising=False)
        monkeypatch.setenv("OSPREY_AUDIT_IDENTITY", "dispatch")
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert located(repo, entry_id)[0].parent == spool_dir(repo, "dispatch")

    @pytest.mark.parametrize(
        "terminal_user",
        [
            pytest.param("   ", id="blank"),
            pytest.param("../elsewhere", id="not-one-path-component"),
        ],
    )
    def test_an_unusable_rung_falls_through(self, emitter, repo, monkeypatch, terminal_user):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", terminal_user)
        monkeypatch.setenv("OSPREY_AUDIT_IDENTITY", "dispatch")
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert located(repo, entry_id)[0].parent == spool_dir(repo, "dispatch")

    def test_the_actor_field_and_the_directory_are_the_same_answer(
        self, emitter, repo, monkeypatch
    ):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "bob")
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert located(repo, entry_id)[0].parent.name == body_of(repo, entry_id)["actor"]

    def test_the_surface_is_the_hook_name_with_one_spelling(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        entry_id = emitter.emit_audit(
            "writes-check", {}, decision="refused", subject="tool", reason="posture"
        )
        assert body_of(repo, entry_id)["surface"] == "hook_writes_check"

    def test_records_append_rather_than_replace(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        for subject in ("one", "two"):
            emitter.emit_audit(
                "limits", {}, decision="refused", subject=subject, reason="limits_violation"
            )
        assert [r["subject"] for r in records(ledger(repo, "alice", "hook_limits"))] == [
            "one",
            "two",
        ]

    def test_one_record_is_one_line(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        entry_id = emitter.emit_audit(
            "limits",
            {},
            decision="refused",
            subject="tool",
            reason="limits_violation",
            detail="a\nb",
        )
        assert len(located(repo, entry_id)[0].read_text(encoding="utf-8").splitlines()) == 1


# --------------------------------------------------------------------------
# Posture provenance — the child-side rule
# --------------------------------------------------------------------------


class TestPostureProvenance:
    """``posture_source`` is read from the marker, never inferred."""

    @pytest.mark.parametrize(
        "marker",
        [
            pytest.param(None, id="absent"),
            pytest.param("  ", id="blank"),
            pytest.param("guessed", id="outside-the-closed-set"),
        ],
    )
    def test_an_unrecognised_marker_is_process(self, emitter, repo, monkeypatch, marker):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        if marker is None:
            monkeypatch.delenv("OSPREY_POSTURE_SOURCE", raising=False)
        else:
            monkeypatch.setenv("OSPREY_POSTURE_SOURCE", marker)
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["posture_source"] == "process"

    @pytest.mark.parametrize("source", ["spawn", "live", "app", "process"])
    def test_a_recognised_marker_is_carried_verbatim(self, emitter, repo, monkeypatch, source):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_POSTURE_SOURCE", source)
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["posture_source"] == source

    @pytest.mark.parametrize(
        ("mode", "posture"),
        [
            pytest.param("readonly", "sandbox", id="readonly"),
            pytest.param("readwrite", "writes", id="readwrite"),
            pytest.param("", "writes", id="empty"),
            pytest.param("READONLY", "writes", id="READONLY"),
        ],
    )
    def test_only_the_exact_readonly_string_sandboxes(
        self, emitter, repo, monkeypatch, mode, posture
    ):
        """The sandbox posture is read from the execution mode, and only an exact ``readonly``."""
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_EXECUTION_MODE", mode)
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["posture"] == posture

    def test_the_session_is_the_exported_posture_key(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_POSTURE_SESSION", "chat-42")
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["session"] == "chat-42"

    def test_no_posture_key_records_a_null_session(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.delenv("OSPREY_POSTURE_SESSION", raising=False)
        monkeypatch.delenv("OSPREY_TERMINAL_SESSION", raising=False)
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        record = body_of(repo, entry_id)
        assert record["session"] is None
        assert "session" in record

    @pytest.mark.parametrize(
        "terminal_session",
        ["chat-0f8e5b9c-3a1d-4b6e-9c2f-7d5a1e3b8c40", "dispatch-run-7"],
        ids=["host-chat", "dispatch"],
    )
    def test_without_a_posture_key_the_session_is_the_terminal_session(
        self, emitter, repo, monkeypatch, terminal_session
    ):
        """A host chat and a dispatch job carry no posture session; their hook
        records file under the terminal session, the value their OTLP resource
        carries as ``terminal.session``."""
        from osprey.build.claude_code_telemetry import terminal_session_env

        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.delenv("OSPREY_POSTURE_SESSION", raising=False)
        launch = terminal_session_env(
            terminal_session, {"OTEL_RESOURCE_ATTRIBUTES": "terminal.session="}
        )
        for name, value in launch.items():
            monkeypatch.setenv(name, value)
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["session"] == terminal_session
        assert launch["OTEL_RESOURCE_ATTRIBUTES"] == f"terminal.session={terminal_session}"

    def test_the_posture_key_wins_over_the_terminal_session(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_POSTURE_SESSION", "chat-42")
        monkeypatch.setenv("OSPREY_TERMINAL_SESSION", "chat-42")
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["session"] == "chat-42"

    def test_the_terminal_session_spelling_is_the_envelopes(self, emitter):
        assert emitter.TERMINAL_SESSION_ENV == osprey_envelope.TERMINAL_SESSION_ENV


# --------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------


class TestBounds:
    """No caller-supplied string can inflate the ledger."""

    def test_detail_is_bounded(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits",
            {},
            decision="refused",
            subject="tool",
            reason="limits_violation",
            detail="x" * 5000,
        )
        assert len(body_of(repo, entry_id)["detail"]) == emitter.AUDIT_MAX_DETAIL_CHARS

    def test_identifier_fields_are_bounded(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="s" * 5000, reason="r" * 5000
        )
        record = body_of(repo, entry_id)
        assert len(record["subject"]) == emitter.AUDIT_MAX_FIELD_CHARS
        assert len(record["reason"]) == emitter.AUDIT_MAX_FIELD_CHARS

    def test_a_long_session_marker_is_bounded(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_POSTURE_SESSION", "s" * 5000)
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="limits_violation"
        )
        assert len(body_of(repo, entry_id)["session"]) == emitter.AUDIT_MAX_FIELD_CHARS

    def test_a_record_at_every_field_bound_still_exceeds_the_append_bound(self, emitter):
        """Why the append bound is a SEPARATE check, not a consequence.

        Every field below is exactly at its own documented limit, and the line
        they encode to is over 2 KB. If this ever stops being true the degrade
        below becomes unreachable and the tests for it become decorative.
        """
        record = {
            "ts": "2026-01-01T00:00:00Z",
            "surface": "hook_limits",
            "actor": "a" * emitter.AUDIT_MAX_FIELD_CHARS,
            "posture": "sandbox",
            "posture_source": "spawn",
            "session": "s" * emitter.AUDIT_MAX_FIELD_CHARS,
            "subject": "b" * emitter.AUDIT_MAX_FIELD_CHARS,
            "decision": "refused",
            "reason": "r" * emitter.AUDIT_MAX_FIELD_CHARS,
            "detail": "d" * emitter.AUDIT_MAX_DETAIL_CHARS,
        }
        assert len(emitter._audit_encode(record)) > emitter.AUDIT_MAX_RECORD_BYTES

    def test_an_oversize_record_drops_detail_and_fits(self, emitter, repo, monkeypatch):
        """The writer's degrade order, restated: supplementary context first.

        The bound is what keeps one ``O_APPEND`` write un-interleavable by the
        other emitters sharing this directory, so a record that cannot fit
        gives up its ``detail`` rather than its atomicity.
        """
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_POSTURE_SESSION", "s" * emitter.AUDIT_MAX_FIELD_CHARS)
        # A long-but-legal identity: the actor is a bounded envelope field too,
        # and it is what pushes an otherwise ordinary deny record over budget.
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "a" * 200)
        entry_id = emitter.emit_audit(
            "limits",
            {},
            decision="refused",
            subject="b" * emitter.AUDIT_MAX_FIELD_CHARS,
            reason="r" * emitter.AUDIT_MAX_FIELD_CHARS,
            detail="d" * emitter.AUDIT_MAX_DETAIL_CHARS,
        )
        body = body_of(repo, entry_id)
        assert len(emitter._audit_encode(body)) <= emitter.AUDIT_MAX_RECORD_BYTES
        assert body["detail"] == emitter.AUDIT_DETAIL_DROPPED

    def test_an_in_budget_record_keeps_its_detail(self, emitter, repo, monkeypatch):
        """The negative control: the degrade fires on size, not on presence."""
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits", {}, decision="refused", subject="tool", reason="posture", detail="key=x"
        )
        assert body_of(repo, entry_id)["detail"] == "key=x"


# --------------------------------------------------------------------------
# Append mechanics
# --------------------------------------------------------------------------


class _ShortWriteOs:
    """``os`` with the first :func:`os.write` truncated, everything else real.

    Substituted for the emitter module's own ``os`` global so only this
    emitter's writes are affected — patching :func:`os.write` itself would
    truncate pytest's own output too.
    """

    def __init__(self, real, cut):
        self._real = real
        self._cut = cut
        self.writes = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def write(self, fd, data):
        self.writes.append(data)
        if len(self.writes) == 1:
            return self._real.write(fd, data[: self._cut])
        return self._real.write(fd, data)


class TestAppendMechanics:
    """One torn write costs one record and leaves nothing for the consumer."""

    def test_a_short_write_leaves_no_segment_and_is_noted(self, emitter, repo, monkeypatch):
        """A filesystem that accepts a partial write without raising leaves half
        a JSON object. The segment holding it is the hook's own and never
        sealed, so it is removed rather than handed to the consumer, and the
        failure lands in ``.errors`` where the consumer reports writer health.
        """
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")

        shim = _ShortWriteOs(os, cut=20)
        with pytest.MonkeyPatch.context() as short_write:
            short_write.setattr(emitter, "os", shim)
            torn = emitter.emit_audit(
                "limits", {}, decision="refused", subject="torn", reason="posture"
            )

        assert torn is None, "a torn record must not report itself as stored"
        directory = spool_dir(repo, "alice")
        assert segments(directory, ".open") == []
        assert segments(directory) == []
        errors = [json.loads(line) for line in (directory / ".errors").read_text().splitlines()]
        assert len(errors) == 1
        assert errors[0]["kind"] == "audit"
        assert "short append" in errors[0]["error"]

        stored = emitter.emit_audit("limits", {}, decision="refused", subject="next", reason="r")
        assert [r["subject"] for r in records(ledger(repo, "alice", "hook_limits"))] == ["next"]
        assert body_of(repo, stored)["subject"] == "next"

    def test_every_call_leaves_only_sealed_segments(self, emitter, repo, monkeypatch):
        """A hook process lives for one decision: nothing may stay ``.open``."""
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        for subject in ("a", "b", "c"):
            assert emitter.emit_audit("limits", {}, decision="refused", subject=subject, reason="r")
            directory = spool_dir(repo, "alice")
            assert segments(directory, ".open") == []
        assert len(segments(directory)) == 3

    def test_a_segment_is_named_and_moded_as_the_writer_names_it(self, emitter, repo, monkeypatch):
        from osprey.agent_record import writer
        from osprey.agent_record.contract import parse_segment_name

        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        segment, _ = located(
            repo, emitter.emit_audit("limits", {}, decision="refused", subject="s", reason="r")
        )
        name = parse_segment_name(segment.name)
        assert name.sealed
        assert name.pid == os.getpid()
        assert name.host == writer._host()
        assert stat.S_IMODE(segment.stat().st_mode) & ~writer.SEGMENT_FILE_MODE == 0

    def test_a_name_collision_starts_a_fresh_segment(self, emitter, repo, monkeypatch):
        """``O_EXCL`` refuses a taken name; the record is not lost to it."""
        import time

        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        directory = spool_dir(repo, "alice")
        directory.mkdir(parents=True)
        stamps = [111, 111, 222]
        real_time_ns = time.time_ns
        monkeypatch.setattr(time, "time_ns", lambda: stamps.pop(0) if stamps else real_time_ns())
        first = emitter.emit_audit("limits", {}, decision="refused", subject="one", reason="r")
        taken = directory / f"{emitter._spool_host()}-{os.getpid()}-111.open"
        taken.write_text("")
        second = emitter.emit_audit("limits", {}, decision="refused", subject="two", reason="r")
        taken.unlink()
        assert body_of(repo, first)["subject"] == "one"
        assert body_of(repo, second)["subject"] == "two"


# --------------------------------------------------------------------------
# Never-raise
# --------------------------------------------------------------------------


class TestNeverRaises:
    """A hook's decision must survive anything the audit trail cannot do."""

    @pytest.mark.skipif(
        os.name != "posix" or os.geteuid() == 0,
        reason="root writes through a mode-500 directory regardless",
    )
    def test_an_unwritable_audit_zone_returns_none(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        blocked = repo / "var"
        blocked.mkdir()
        blocked.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            assert (
                emitter.emit_audit(
                    "limits", {}, decision="refused", subject="tool", reason="limits_violation"
                )
                is None
            )
        finally:
            blocked.chmod(stat.S_IRWXU)

    def test_an_audit_zone_blocked_by_a_file_returns_none(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        (repo / "var").write_text("not a directory")
        assert (
            emitter.emit_audit(
                "limits", {}, decision="refused", subject="tool", reason="limits_violation"
            )
            is None
        )

    def test_a_repo_root_that_cannot_be_resolved_returns_none(self, emitter, monkeypatch):
        monkeypatch.setattr(emitter, "get_repo_root", lambda *_: (_ for _ in ()).throw(OSError))
        assert (
            emitter.emit_audit(
                "limits", {}, decision="refused", subject="tool", reason="limits_violation"
            )
            is None
        )

    def test_an_unserialisable_detail_returns_none_rather_than_raising(
        self, emitter, repo, monkeypatch
    ):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        assert (
            emitter.emit_audit(
                "limits",
                {},
                decision="refused",
                subject="tool",
                reason="limits_violation",
                detail=object(),
            )
            is None
        )

    def test_a_non_mapping_hook_input_does_not_raise(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        entry_id = emitter.emit_audit(
            "limits", None, decision="refused", subject="tool", reason="limits_violation"
        )
        assert body_of(repo, entry_id)["subject"] == "tool"


# --------------------------------------------------------------------------
# The deny and ask sites, run as Claude Code runs them
# --------------------------------------------------------------------------


class TestWritesCheckDenies:
    """Both posture refusals and the kill switch record."""

    def test_the_posture_deny_records(self, repo, project_env):
        env = {**project_env, "OSPREY_EXECUTION_MODE": "readonly"}
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
            env=env,
        )
        assert result.returncode == 0
        assert decision_of(result) == "deny"
        record = records(ledger(repo, "alice", "hook_writes_check"))[0]
        assert record["decision"] == "refused"
        assert record["reason"] == "posture"
        assert record["subject"] == "mcp__controls__channel_write"
        assert record["posture"] == "sandbox"

    def test_a_wildcard_matched_tool_records_the_posture_deny(self, repo, project_env, tmp_path):
        """A facility-custom server's tools reach the gate through the registry's
        ``mcp__<server>__.*`` matcher, and refuse under the same reason word."""
        hook_config = tmp_path / "hook_config.json"
        hook_config.write_text(json.dumps({"write_tools": ["mcp__bluesky__.*"]}))
        env = {
            **project_env,
            "OSPREY_EXECUTION_MODE": "readonly",
            "OSPREY_HOOK_CONFIG": str(hook_config),
        }
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__bluesky__queue_add", "tool_input": {}},
            env=env,
        )
        assert decision_of(result) == "deny"
        record = records(ledger(repo, "alice", "hook_writes_check"))[0]
        assert record["reason"] == "posture"
        assert record["subject"] == "mcp__bluesky__queue_add"

    def test_the_kill_switch_deny_records(self, repo, project_env):
        (repo / "config.yml").write_text("control_system:\n  writes: never\n")
        env = {**project_env, "OSPREY_CONFIG": str(repo / "config.yml")}
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
            env=env,
        )
        assert decision_of(result) == "deny"
        record = records(ledger(repo, "alice", "hook_writes_check"))[0]
        assert record["decision"] == "refused"
        # Every verdict deny records the one reason word; the detail says which term.
        assert record["reason"] == "posture"
        assert "reason=tier_never" in record["detail"]

    def test_an_allowed_call_records_nothing(self, repo, project_env, monkeypatch):
        (repo / "config.yml").write_text("control_system:\n  writes: allowed\n")
        _switch_on_for_alice(repo, monkeypatch)
        env = {**project_env, "OSPREY_CONFIG": str(repo / "config.yml")}
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
            env=env,
        )
        assert result.returncode == 0
        assert not (repo / "var" / "spool").exists()

    def test_the_posture_deny_survives_an_unwritable_audit_zone(self, repo, project_env):
        blocked = repo / "var"
        blocked.mkdir()
        blocked.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            result = run_hook(
                "osprey_writes_check.py",
                {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
                env={**project_env, "OSPREY_EXECUTION_MODE": "readonly"},
            )
            assert result.returncode == 0
            assert decision_of(result) == "deny"
        finally:
            blocked.chmod(stat.S_IRWXU)

    @pytest.mark.usefixtures("repo")
    def test_the_record_does_not_reach_stdout(self, project_env):
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
            env={**project_env, "OSPREY_EXECUTION_MODE": "readonly"},
        )
        assert json.loads(result.stdout.strip())["hookSpecificOutput"]["permissionDecision"] == (
            "deny"
        )


class TestOtherHookDenies:
    """Every other hook that refuses records the same way."""

    def test_the_memory_guard_deny_records(self, repo, project_env):
        result = run_hook(
            "osprey_memory_guard.py",
            {"tool_name": "Write", "tool_input": {"file_path": str(repo / "secrets.txt")}},
            env=project_env,
        )
        assert decision_of(result) == "deny"
        record = records(ledger(repo, "alice", "hook_memory_guard"))[0]
        assert record["decision"] == "refused"
        assert record["subject"] == str(repo / "secrets.txt")

    def test_the_memory_guard_records_a_missing_path(self, repo, project_env):
        result = run_hook(
            "osprey_memory_guard.py",
            {"tool_name": "Write", "tool_input": {}},
            env=project_env,
        )
        assert decision_of(result) == "deny"
        record = records(ledger(repo, "alice", "hook_memory_guard"))[0]
        assert record["reason"] == "no_path"
        assert record["subject"] == "Write"

    def test_an_allowed_plan_write_records_nothing(self, repo, project_env, hook_home, monkeypatch):
        """The negative control the emitter needs: an ALLOW writes no record.

        The guard's one ``Write`` allow is the plan file while planning (a note
        is asked, never allowed), so the target is derived through the guard's
        own :func:`resolve_plans_dir` rather than spelled out here: a
        hand-written path the guard does not recognise is denied, and an audit
        record on the allow branch would go unnoticed.

        ``CLAUDE_CONFIG_DIR`` is set to a fully resolved path — the container's
        own shape — so a ``$HOME`` reached through a symlink cannot make the
        resolved target and the plans directory disagree for reasons that have
        nothing to do with the rule under test.
        """
        config_dir = hook_home.resolve() / ".claude"
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
        plans = import_hook("osprey_memory_guard").resolve_plans_dir()
        plans.mkdir(parents=True, exist_ok=True)

        result = run_hook(
            "osprey_memory_guard.py",
            {
                "tool_name": "Write",
                "permission_mode": "plan",
                "tool_input": {"file_path": str(plans / "plan.md")},
            },
            env={
                **project_env,
                "HOME": str(hook_home),
                "USERPROFILE": str(hook_home),
                "CLAUDE_CONFIG_DIR": str(config_dir),
            },
        )
        assert result.returncode == 0
        assert decision_of(result) == "allow"
        assert not (repo / "var" / "spool").exists()

    def test_the_memory_guard_note_ask_records(self, repo, project_env, hook_home, monkeypatch):
        """A note write is asked, and the ask lands in the ledger as an ask."""
        config_dir = hook_home.resolve() / ".claude"
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
        memory = import_hook("osprey_memory_guard").resolve_memory_dir(str(repo))
        memory.mkdir(parents=True, exist_ok=True)

        result = run_hook(
            "osprey_memory_guard.py",
            {
                "tool_name": "Write",
                "permission_mode": "default",
                "tool_input": {"file_path": str(memory / "notes.md"), "content": "A note.\n"},
            },
            env={
                **project_env,
                "HOME": str(hook_home),
                "USERPROFILE": str(hook_home),
                "CLAUDE_CONFIG_DIR": str(config_dir),
            },
        )
        assert result.returncode == 0
        assert decision_of(result) == "ask", result.stderr
        record = records(ledger(repo, "alice", "hook_memory_guard"))[0]
        assert record["decision"] == "ask"
        assert record["subject"] == "notes.md"
        assert record["reason"] == "note_approval"

    def test_the_limits_deny_records(self, repo, project_env):
        """Run from *repo*: this hook loads ``osprey_connectors``, which applies the
        ``.env`` chain at the working directory's repo, so a checkout's own ``.env``
        could otherwise switch on the hook's debug line."""
        database = repo / "channel_limits.json"
        database.write_text(
            json.dumps({"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}})
        )
        config = repo / "config.yml"
        config.write_text(
            yaml.dump(
                {
                    "control_system": {
                        "type": "virtual_accelerator",
                        "connector": {"virtual_accelerator": {"serving": "in_process"}},
                        "writes": "allowed",
                        "limits_checking": {
                            "enabled": True,
                            "database_path": str(database),
                            "mode": "exclusive",
                        },
                    }
                }
            )
        )
        env = {**project_env, "OSPREY_CONFIG": str(config), "CONFIG_FILE": str(config)}
        result = run_hook(
            "osprey_limits.py",
            {
                "tool_name": "mcp__controls__channel_write",
                "tool_input": {"operations": [{"channel": "TEST:PV", "value": 999.0}]},
            },
            env=env,
            cwd=repo,
        )
        assert decision_of(result) == "deny", result.stderr
        record = records(ledger(repo, "alice", "hook_limits"))[0]
        assert record["decision"] == "refused"
        assert record["reason"] == "limits_violation"
        assert record["subject"] == "mcp__controls__channel_write"
        assert record["detail"] == "violations=1"

    def test_the_limits_record_carries_no_channel_value(self, repo, project_env):
        """The violation lines name the refused VALUE; the ledger never does."""
        database = repo / "channel_limits.json"
        database.write_text(
            json.dumps({"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}})
        )
        config = repo / "config.yml"
        config.write_text(
            yaml.dump(
                {
                    "control_system": {
                        "type": "virtual_accelerator",
                        "connector": {"virtual_accelerator": {"serving": "in_process"}},
                        "writes": "allowed",
                        "limits_checking": {
                            "enabled": True,
                            "database_path": str(database),
                            "mode": "exclusive",
                        },
                    }
                }
            )
        )
        env = {**project_env, "OSPREY_CONFIG": str(config), "CONFIG_FILE": str(config)}
        result = run_hook(
            "osprey_limits.py",
            {
                "tool_name": "mcp__controls__channel_write",
                "tool_input": {"operations": [{"channel": "TEST:PV", "value": 987654.0}]},
            },
            env=env,
            cwd=repo,
        )
        assert decision_of(result) == "deny", result.stderr
        assert "987654" not in ledger(repo, "alice", "hook_limits").read_text()

    def test_the_approval_ask_records(self, repo, project_env, tmp_path, monkeypatch):
        _switch_on_for_alice(repo, monkeypatch)
        config = repo / "config.yml"
        config.write_text(
            yaml.dump(
                {
                    "approval": {
                        "enabled": True,
                        "default_policy": "selective",
                        "requires_approval": ["channel_write", "execute"],
                    },
                    "control_system": {"writes": "allowed"},
                }
            )
        )
        hook_config = tmp_path / "approval_hook_config.json"
        hook_config.write_text(
            json.dumps(
                {
                    "server_prefixes": ["mcp__controls__", "mcp__python__"],
                    "framework_prefixes": ["mcp__controls__", "mcp__python__"],
                    "approval_prefixes": ["mcp__controls__", "mcp__python__"],
                }
            )
        )
        env = {
            **project_env,
            "OSPREY_CONFIG": str(config),
            "CONFIG_FILE": str(config),
            "OSPREY_HOOK_CONFIG": str(hook_config),
        }
        result = run_hook(
            "osprey_approval.py",
            {
                "tool_name": "mcp__controls__channel_write",
                "tool_input": {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
            },
            env=env,
        )
        assert decision_of(result) == "ask", result.stderr
        record = records(ledger(repo, "alice", "hook_approval"))[0]
        assert record["decision"] == "ask"
        assert record["subject"] == "mcp__controls__channel_write"
        assert record["reason"] == "approval_required"

    def test_an_allowed_call_records_no_ask(self, repo, project_env, tmp_path):
        config = repo / "config.yml"
        config.write_text(
            yaml.dump(
                {
                    "approval": {"enabled": False},
                    "control_system": {"writes": "allowed"},
                }
            )
        )
        hook_config = tmp_path / "approval_hook_config.json"
        hook_config.write_text(
            json.dumps(
                {
                    "server_prefixes": ["mcp__controls__", "mcp__python__"],
                    "framework_prefixes": ["mcp__controls__", "mcp__python__"],
                    "approval_prefixes": ["mcp__controls__", "mcp__python__"],
                }
            )
        )
        env = {
            **project_env,
            "OSPREY_CONFIG": str(config),
            "CONFIG_FILE": str(config),
            "OSPREY_HOOK_CONFIG": str(hook_config),
        }
        result = run_hook(
            "osprey_approval.py",
            {
                "tool_name": "mcp__controls__channel_write",
                "tool_input": {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
            },
            env=env,
        )
        assert result.returncode == 0
        assert decision_of(result) != "ask"
        assert not ledger(repo, "alice", "hook_approval").exists()

    def test_the_ask_decision_word_is_outside_the_envelopes_two(self, emitter):
        """``ask`` is the third word this surface needs; the envelope allows it."""
        assert emitter.AUDIT_DECISION_ASK not in osprey_envelope.DECISIONS
        assert (
            osprey_envelope.AuditEnvelope(
                surface="hook_approval",
                actor="alice",
                posture="writes",
                posture_source="process",
                session=None,
                subject="tool",
                decision=emitter.AUDIT_DECISION_ASK,
                reason="approval_required",
            ).decision
            == "ask"
        )


# --------------------------------------------------------------------------
# The spool: constants, line bytes, off switch, consumer
# --------------------------------------------------------------------------


class TestSpoolParity:
    """Every spool literal the hook restates, pinned to the one it restates."""

    def test_the_spool_env_and_off_switch_are_the_contracts(self, emitter):
        from osprey.agent_record import contract

        assert emitter.SPOOL_DIR_ENV == contract.SPOOL_DIR_ENV
        assert emitter.RECORD_OFF_ENV == contract.RECORD_OFF_ENV
        assert emitter.RECORD_OFF_VALUE == contract.RECORD_OFF_VALUE

    def test_segment_suffixes_and_the_errors_file_are_the_contracts(self, emitter):
        from osprey.agent_record import contract

        assert emitter.SPOOL_OPEN_SUFFIX == contract.OPEN_SUFFIX
        assert emitter.SPOOL_SEALED_SUFFIX == contract.SEALED_SUFFIX
        assert emitter.SPOOL_ERRORS_FILE == contract.WRITER_ERRORS_FILE

    def test_the_kind_is_the_contracts_audit_kind(self, emitter):
        from osprey.agent_record import contract

        assert emitter.KIND_AUDIT == contract.KIND_AUDIT

    def test_the_debug_kind_and_source_marker_are_the_readers(self, emitter):
        from osprey.agent_record import contract, reader

        assert emitter.KIND_DEBUG == contract.KIND_DEBUG
        assert emitter.SOURCE_FIELD == reader.SOURCE_FIELD
        assert emitter.DEBUG_SOURCE_HOOK == "hook"

    def test_modes_and_create_flags_are_the_writers(self, emitter):
        from osprey.agent_record import writer

        assert emitter.SPOOL_SEGMENT_MODE == writer.SEGMENT_FILE_MODE
        assert emitter._SPOOL_CREATE_FLAGS == writer._CREATE_FLAGS

    def test_the_line_id_fields_are_the_contracts_in_its_order(self, emitter):
        from osprey.agent_record import contract

        assert emitter.SPOOL_LINE_ID_FIELDS == (*contract._SPOOL_TOKEN_FIELDS, "on_behalf_of")

    def test_the_conversation_env_names_are_the_frameworks(self, emitter):
        from osprey.audit import call as osprey_call

        assert emitter.CONVERSATION_ENV == osprey_call._OSPREY_CONVERSATION_ENV
        assert emitter.HARNESS_CONVERSATION_ENV == osprey_call._HARNESS_CONVERSATION_ENV

    def test_the_segment_host_is_the_writers(self, emitter):
        from osprey.agent_record import writer

        assert emitter._spool_host() == writer._host()

    def test_a_line_is_byte_for_byte_what_the_writer_writes(self, emitter, repo, monkeypatch):
        """The writer's encoding of the parsed line reproduces the hook's bytes."""
        from osprey.agent_record import contract, writer

        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        monkeypatch.setenv("OSPREY_TERMINAL_SESSION", " term-7 ")
        entry_id = emitter.emit_audit(
            "limits",
            {"session_id": "conv-1", "tool_use_id": "toolu_1"},
            decision="refused",
            subject="tool",
            reason="limits_violation",
            detail="caf\u00e9",
        )
        segment, line = located(repo, entry_id)
        raw = segment.read_bytes()
        assert raw == writer._encode(contract.parse_spool_line(raw))
        assert list(line) == [
            "entry_id",
            "kind",
            "ts",
            "session_id",
            "terminal_session",
            "tool_use_id",
            "body",
        ]
        assert line["kind"] == "audit"
        assert line["ts"] == line["body"]["ts"]
        assert line["session_id"] == "conv-1"
        assert line["terminal_session"] == "term-7"
        assert line["tool_use_id"] == "toolu_1"
        assert "caf\u00e9".encode() in raw, "the line is UTF-8, not ASCII-escaped"

    def test_without_a_hook_session_the_conversation_comes_from_the_env(
        self, emitter, repo, monkeypatch
    ):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.delenv("OSPREY_TELEMETRY_SESSION_ID", raising=False)
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "harness-conv")
        entry_id = emitter.emit_audit("limits", {}, decision="refused", subject="t", reason="r")
        assert located(repo, entry_id)[1]["session_id"] == "harness-conv"
        monkeypatch.setenv("OSPREY_TELEMETRY_SESSION_ID", "osprey-conv")
        entry_id = emitter.emit_audit("limits", {}, decision="refused", subject="t", reason="r")
        assert located(repo, entry_id)[1]["session_id"] == "osprey-conv"

    def test_no_session_anywhere_omits_the_field(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        for name in ("OSPREY_TELEMETRY_SESSION_ID", "CLAUDE_CODE_SESSION_ID"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv("OSPREY_TERMINAL_SESSION", raising=False)
        entry_id = emitter.emit_audit("limits", {}, decision="refused", subject="t", reason="r")
        line = located(repo, entry_id)[1]
        assert "session_id" not in line
        assert "terminal_session" not in line


class TestSpoolRouting:
    """The launcher's directory wins; the off switch writes nothing at all."""

    def test_the_launchers_spool_dir_wins(self, emitter, repo, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        named = tmp_path / "bound" / "alice"
        monkeypatch.setenv("OSPREY_SPOOL_DIR", str(named))
        entry_id = emitter.emit_audit("limits", {}, decision="refused", subject="t", reason="r")
        assert entry_id
        assert [line["entry_id"] for line in spool_lines(named)] == [entry_id]
        assert not (repo / "var" / "spool").exists()

    def test_the_off_switch_writes_nothing(self, emitter, repo, monkeypatch):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_AGENT_RECORD_OFF", "1")
        resolved = []
        monkeypatch.setattr(emitter, "get_repo_root", lambda *a: resolved.append(a) or str(repo))
        assert emitter.emit_audit("limits", {}, decision="refused", subject="t", reason="r") is None
        assert resolved == [], "the off switch answers before a directory is resolved"
        assert not (repo / "var").exists()

    @pytest.mark.parametrize("value", ["0", "", "true", " 1"])
    def test_only_the_exact_value_turns_the_record_off(self, emitter, repo, monkeypatch, value):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_AGENT_RECORD_OFF", value)
        assert emitter.emit_audit("limits", {}, decision="refused", subject="t", reason="r")

    def test_the_deny_holds_with_the_record_off(self, repo, project_env):
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
            env={
                **project_env,
                "OSPREY_EXECUTION_MODE": "readonly",
                "OSPREY_AGENT_RECORD_OFF": "1",
            },
        )
        assert result.returncode == 0
        assert decision_of(result) == "deny"
        assert not (repo / "var" / "spool").exists()

    def test_a_hook_process_leaves_only_sealed_segments(self, repo, project_env):
        result = run_hook(
            "osprey_writes_check.py",
            {"tool_name": "mcp__controls__channel_write", "tool_input": {}},
            env={**project_env, "OSPREY_EXECUTION_MODE": "readonly"},
        )
        assert decision_of(result) == "deny"
        directory = spool_dir(repo, "alice")
        assert segments(directory, ".open") == []
        assert len(segments(directory)) == 1


class TestTheConsumerTakesHookLines:
    """What a hook writes is what agent-record ingests: no refused line."""

    def test_an_in_process_entry_is_consumed(self, emitter, repo, monkeypatch, spool_zone):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        spool_zone.spool_for("alice")
        entry_id = emitter.emit_audit(
            "writes-check",
            {"session_id": "conv-9", "tool_use_id": "toolu_9"},
            decision="refused",
            subject="mcp__controls__channel_write",
            reason="posture",
        )
        (entry,) = spool_zone.recorded_entries("audit")
        assert entry.key == f"sp:alice:{entry_id}"
        assert entry.identity == "alice"
        assert entry.session_id == "conv-9"
        assert entry.tool_use_id == "toolu_9"
        assert entry.body["surface"] == "hook_writes_check"
        assert entry.body["decision"] == "refused"
        assert entry.body["actor"] == "alice"

    def test_a_hook_process_segment_is_consumed(self, project_env, spool_zone):
        directory = spool_zone.spool_for("alice")
        result = run_hook(
            "osprey_writes_check.py",
            {
                "tool_name": "mcp__controls__channel_write",
                "tool_input": {},
                "session_id": "conv-3",
                "tool_use_id": "toolu_3",
            },
            env={
                **project_env,
                "OSPREY_EXECUTION_MODE": "readonly",
                "OSPREY_SPOOL_DIR": str(directory),
            },
        )
        assert decision_of(result) == "deny"
        assert segments(directory, ".open") == []
        (entry,) = spool_zone.recorded_entries("audit")
        assert entry.identity == "alice"
        assert entry.session_id == "conv-3"
        assert entry.tool_use_id == "toolu_3"
        assert entry.body["reason"] == "posture"
        assert entry.body["posture"] == "sandbox"
        assert segments(directory) == [], "the consumer removes a committed sealed segment"
