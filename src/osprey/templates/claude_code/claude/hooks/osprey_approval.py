#!/usr/bin/env python3
"""
---
name: Human Approval Gate
description: Requires human approval for dangerous operations based on per-tool policy
summary: Requires human approval for dangerous operations
event: PreToolUse, PostToolUse, PostToolUseFailure, Stop, StopFailure
tools: channel_write, control_target_set, channel_read, archiver_read, execute, execute_file, pyaml_measure, pyaml_apply, setup_patch, add_panel_to_rail, remove_panel_from_rail, register_panel, entry_create, entry_publish, draft_concept, queue_add, queue_start, queue_stop, queue_remove, stop_run, write_plan, validate_plan, manual_fire, pause_job, cancel_job, mcp__canopy__new_screen, mcp__canopy__patch_node, mcp__canopy__add_node, mcp__canopy__remove_node, mcp__canopy__convert_legacy, mcp__canopy__delete_draft, mcp__canopy__request_push
safety_layer: 2
---

The ``tools:`` line documents what this hook gates; it is not a matcher. The
matchers come from each server's hook rules. Bare names are OSPREY's own MCP
tools; ``mcp__canopy__*`` names are tools of the external CANOPY server.

## Flow

```
stdin ──► Parse JSON
              │
              ├── PostToolUse / PostToolUseFailure ──► ask stamp for this
              │        tool_use_id? file `approved`, drop it; EXIT, with the note
              │        as `additionalContext` if a person approved it
              ├── Stop / StopFailure ──► this conversation's unconsumed ask
              │        stamps: file `denied`, drop them; EXIT (no output)
              ▼
         Is OSPREY tool?  ──NO──► EXIT (allow)
              │
             YES
              │
              ▼
         plan mode, and the plan-mode
         rule denies it?  ──YES──► EXIT, no decision
              │
             NO
              │
              ▼
         application confirm tool
         (app_confirms)?  ──YES──► DENY in a dispatch job or an
              │                    unprompted permission mode, else
             NO                    ASK a person, bound to its inputs
              │
              ▼
         Load config.yml
              │
              ▼
  (application tools and the other governed tools leave
   this flow after the denies: see "The write switch's
   position" below)
              │
              ▼
  Is this call a write, and is the deployment
  NOT armed for the target it would act on?
     │                    │
    YES                  NO
     │                    │
     ▼                    │
  EXIT, no decision       │
  (writes_check's deny    │
   or the tool's own      │
   lane gate refuses it)  │
                          ▼
                 approval section
                          │
                          ▼
  not a mapping, or enabled
  not true/false?  ──YES──► DENY (names the fix)
     │
    NO
     │
     ▼
  application tool (app_approvals)?  ──YES──► its declaration describes,
     │                                        the switch's position decides:
    NO                                        DENY with its guidance, or
     │                                        asked ──► ASK bound to what it showed
     │                                        allowed ──► EXIT (allow), bound and stamped
     ▼
  enabled: false?  ──YES──► EXIT (allow)
     │
    NO
     │
     ▼
  Look up policy for tool
  (fallback: default_policy)
     │
     ├── refuse ────► DENY (refused for this login; names who can change it)
     ├── skip ──────► EXIT (allow)
     ├── selective ──► Content analysis (execute: write patterns)
     └── always ────► ASK (with tool details)
```

## Details

Per-tool policies from `approval.tools` in config.yml:
- **refuse**: while approval is on, a tool the write switch does not govern
  never runs for this login; every call is denied with one sentence the
  assistant can pass on, in a dispatch run as well. It does not outrank the
  checks above it: `enabled: false`, the write switch and the deny lists
  still decide first
- **skip**: tool allowed without prompt
- **always**: every call requires approval
- **selective**: content-aware (execute checks write patterns + exec mode)
- **enabled: false**: global toggle disables all approval
- **enabled** other than true/false (or an `approval` that is not a mapping):
  every call is denied with the fix
- **default_policy**: fail-closed default for unmapped tools
- a tool in hook_config.json's `session_ask_groups` with no entry of its own
  gets no decision from this hook in the `default` mode: the permission flow
  asks, and the operator's session allow answers the calls after it

Creates an approval-preview notebook of the code whenever
`execute` requires approval (write mode, write patterns, or always policy).

## Write posture

Ahead of all of that, a write tool whose target this deployment has not armed
exits with NO decision at all, so that the layer which refuses it — the
`osprey_writes_check` deny, or `queue_start`'s own lane gate — is not reopened
by an approval prompt. Posture is per target, so the same tool on the same
deployment can defer on one target and prompt on the other; the operator's own
per-target narrowing in the control-context record counts the same way as a
config disarm, because `osprey_writes_check` reads the same record. A target
whose write tier is not stated has the tier `never`, so its writes defer here
like any other refusal; silence never means a prompt.

## Application tools

A tool keyed in `hook_config.json`'s `app_approvals` (by full name) is governed
by construction — its server declares it in `writes:` — so the switch's position
decides it as below, and its declaration describes the call: an OSPREY header
(application, tool, target, machine words, "this call writes", the position),
the rendered template and display lines over the call's input and the state
read from `/panel/<panel_id><state_path>`. The call is bound to
`approved_target` and the declared `bind` fields; at `asked` it is put to a
person bound to what the prompt showed, at `allowed` it runs bound and stamped
the same way. It is refused, never asked, when its `require` is unmet, when the
state cannot be read within the pre-flight budget, or when the render does not
hand the tool to the switch. A list of display lines over the renderer's limits
does not stop the call: it is left out, and a row of the hook's own says so. A
dispatch job runs no tool that binds fetched state or that
`dispatch.denied_app_tools` names.

A tool keyed in `app_confirms` acts outside the control system. It is decided
ahead of the write posture and the approval section, and by neither: every call
is put to a person, bound to the declared digests of its inputs, and the stamp
names `approver: human`. It is refused, never asked, in a dispatch job and under
a permission mode in which the harness shows no prompt.

An ask of either kind that reaches a person has an `ask_state`, on its stamp and
its record entry: `complete`, or `warned` when a part of the prompt was cut, left
out or may be out of view in a terminal (`_app_ask`).

## The write switch's position

For a governed tool (`governed_tools` in hook_config.json) the switch decides, and
`approval.enabled`, `approval.default_policy` and `approval.tools.*` are not read:

- a read-only call runs unprompted in every position, unless its code names the
  posture store;
- a write the verdict refuses defers, as above;
- at `asked` the call is put to a person, and its stamp says `position: "asked"`;
- at `allowed` the call is bound and stamped as an ask would be, and filed on the
  agent record as `approved`/`switch`. Outside a dispatch run it is allowed; in a dispatch
  run it is sent as an ask, because the ask is what carries `updatedInput` past the
  worker's backstop;
- code naming the posture store is put to a person in every position, and denied
  in a dispatch run, where nobody can be asked.

A governed write this hook cannot place keeps its prompt. Every other tool takes
the policy flow above.

## Write-approval stamps

A `channel_write` ask also leaves a *stamp* beside the control context: the
target, the generation and the audit session this prompt was rendered against,
written before the dialog is shown. The controls server reads it back when the
tool finally runs and refuses the write if the deployment has moved since — see
`_stamp_write_approval` for the correlation key and the multi-session rule. The
stamp is an enrichment, never a gate: a render that cannot write one simply
produces a prompt the server cannot cross-check, exactly as every older render
already does.

## The answer to an ask

Every ask also leaves an *ask stamp* keyed by the call's `tool_use_id`. The
harness has no event for a human "No", so the answer is read from what it
does emit: `PostToolUse` / `PostToolUseFailure` for that id means the call ran
(`approved`), and a stamp of this conversation still unconsumed at `Stop` /
`StopFailure` means it did not (`denied` — declined or interrupted). Neither
branch makes a decision. A call a person approved at its prompt gets the
approval as `additionalContext` on that outcome event: the model cannot see the
prompt, so the note is how it learns the call was approved.

An `execute` ask also leaves its review notebook to be settled. Once the outcome is known,
the status line reads `Ran`, `Failed` or `Not run`, and names the approver the stamp
records. The pinned CLI sends no outcome event for a declined call, so its review is
settled at `Stop`, as any unconsumed ask is.

## Code review ahead of the prompt

Where the deployment turns on code review (`code_review` in config.yml), an `execute`
or `execute_file` ask in a reviewed mode has its code read by the reviewer BEFORE the
operator sees the prompt. A block in blocking mode denies the call with the reasons and
asks nobody. Every other answer goes onto the prompt and into the Approval preview, and
the ask stamp records the digest of the reviewed code with what the agent is told, so
the executor's own review — the backstop for a run no prompt saw — does not read the
same code twice. Anything short of a verdict (no `osprey` on this interpreter, a section
that cannot be read, a file the tool will refuse, a reviewer that did not answer in
advisory mode) leaves the ask as it was and the executor's review in place. The time
the review may take comes out of `--budget`, which the render grows by the review's
deadline on these two tools.

## Bluesky plan lanes

A deployment that renders two plan lanes — one Bluesky stack per control-system
target — turns "queue this" and "start the queue" into questions about WHICH
machine. The queue describers therefore name the lane an operation binds to,
fetch their detail from that lane's own bridge, and say out loud when a start
names a lane the session has switched away from (which the deployment refuses).
The lane map is render-time truth read from the config's ``services.<lane>``
blocks; the control target still comes only from the record. A single-lane
deployment has nothing to address and renders exactly what it always did.
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import time
import tokenize
from pathlib import Path
from typing import Any, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osprey_hook_log import (
    AUDIT_DECISION_APPROVED,
    AUDIT_DECISION_ASK,
    AUDIT_DECISION_DENIED,
    AUDIT_DECISION_REFUSED,
    approval_text,
    builtin_tool_name,
    emit_audit,
    escape_backslashes,
    get_hook_input,
    get_project_dir,
    get_repo_root,
    is_governed,
    is_write_call,
    is_write_tool,
    load_hook_config,
    load_osprey_config,
    locate_osprey_config,
    log_hook,
    short_tool_name,
    spelled_out,
    terminal_shows_whole,
    write_tools,
)

# The shared, stdlib-only reader for the control-context record — the ONLY
# source this hook consults for target identity (see `_target_line`). Imported
# here, while this file's own directory is still the first `sys.path` entry the
# line above put there, because the reader is a sibling script rather than an
# installed module.
#
# The import is guarded because a project rendered before the switch capability
# existed has no such sibling, and an approval prompt that failed to render at
# all would be a far worse outcome than one that says the target is unknown. A
# missing reader therefore lands on exactly the same explicit baseline line as
# unreadable state.
try:
    import osprey_target_state as _target_state
except Exception:  # pragma: no cover - older render without the reader
    _target_state = None  # type: ignore[assignment]  # the sibling is absent

# The plan-mode rule, a sibling script like the reader above. Guarded the same
# way: a render without it has no early exit below, so the hook asks as before.
try:
    import osprey_plan_mode as _plan_mode
except Exception:  # pragma: no cover - render without the plan-mode rule
    _plan_mode = None  # type: ignore[assignment]  # the sibling is absent

# The shared, stdlib-only file helper the stamps are written through, a sibling
# script like the reader above. Guarded the same way: without it no stamp is
# written, which every caller already treats as "no stamp".
try:
    import osprey_safety_file as _safety_file
except Exception:  # pragma: no cover - render without the helper
    _safety_file = None  # type: ignore[assignment]  # the sibling is absent

# The shared, stdlib-only prompt renderer, a sibling script like the two above.
# Its control-character escaper is the one every label on this prompt goes
# through (`_sanitize_label`). Guarded the same way; without it the labels fall
# back to a stricter escape of their own.
try:
    import osprey_prompt_render as _prompt_render
except Exception:  # pragma: no cover - render without the renderer
    _prompt_render = None  # type: ignore[assignment]  # the sibling is absent

#: When this hook process entered, as a `time.monotonic` instant.
#:
#: The harness kills the hook a fixed number of seconds after it launches it,
#: and that clock starts here — not when the pre-flight fetches begin. Every
#: second this prompt spends before the first preview (reading the config,
#: taking the `GET /queue` snapshot) is a second the harness has already
#: counted, so the pre-flight deadline is measured from THIS instant rather
#: than from wherever the render happens to reach. Taken at import so it
#: cannot drift behind whatever work a later caller does first.
_HOOK_ENTERED_AT = time.monotonic()

# Fallback write patterns: used when osprey is not importable (e.g., standalone hook).
# Must stay in sync with get_framework_standard_patterns()["write"] (32 patterns).
# The parity test in test_approval_hook.py enforces this.
_FALLBACK_WRITE_PATTERNS = [
    # osprey.runtime unified API
    r"\bwrite_channel\s*\(",
    r"\bwrite_channels\s*\(",
    # EPICS Channel Access (aioca, pyepics)
    r"\bcaput\s*\(",
    r"epics\.caput\(",
    r"\.put\s*\(",
    r"\.set_value\s*\(",
    r"PV\([^)]*\)\.put",
    r"epics\.PV\([^)]*\)\.put",
    # PVAccess (p4p) - anchored to p4p; a bare r"\.post\s*\(" would flag
    # every requests.post() in ordinary analysis code
    r"\bp4p\b[\s\S]*?\.put\s*\(",
    r"\bp4p\b[\s\S]*?\.post\s*\(",
    r"\.rpc\s*\(",
    r"\bSharedPV\b",
    # PVAccess / Channel Access (pvaPy) - the generic r"\.put\s*\(" misses the
    # typed setters, asyncPut and parsePut; unanchored, for an import that
    # never writes the token pvaccess, and named, so OpenCV's putText is not one
    r"\.put(?:Get|Boolean|Byte|Double|Float|Int|Long|Short|String|ScalarArray"
    r"|UByte|UInt|ULong|UShort|AsDoubleArray)\w*\s*\(",
    r"\.asyncPut\s*\(",
    r"\.parsePut\w*\s*\(",
    r"\bRpcClient\s*\(",
    r"\bpvaccess\b[\s\S]*?\.invoke\s*\(",
    r"\b(?:PvaServer|PvaMirrorServer|RpcServer|CaIoc)\b",
    # Tango through PyTango
    r"DeviceProxy\([^)]*\)\.write_attribute\(",
    r"\.write_attribute\s*\(",
    r"\.write_attribute_asynch\s*\(",
    r"tango\.DeviceProxy\([^)]*\)\.write",
    # DOOCS (doocs4py) - anchored to doocs4py; a bare r"\.set\s*\(" would
    # flag every set() call in ordinary analysis code
    r"\bdoocs4py\b[\s\S]*?\.set\s*\(",
    # OPC UA (asyncua, python-opcua) - write_attribute and set_value are
    # matched above
    r"\.write_values?\s*\(",
    r"\.write_attributes\s*\(",
    r"\.write_params\s*\(",
    r"\.call_method\s*\(",
    r"\._?send_request\s*\(",
    r"\b(?:Write|Call|HistoryUpdate|AddNodes|AddReferences|DeleteNodes|DeleteReferences)Request\s*\(",
    # LabVIEW
    r"labview\.set_control\(",
    r"\.SetControlValue\(",
    # Direct connector access
    r"connector\.write_channel\(",
]

# Pattern detection: prefer framework module (regex-based, config-driven, 32 patterns)
# with graceful fallback to regex matching against _FALLBACK_WRITE_PATTERNS
try:
    from osprey.services.python_executor.analysis.pattern_detection import (
        detect_control_system_operations,
    )

    def has_write_patterns(code: str, config: dict | None = None) -> bool:
        """Check if code contains control system write patterns (framework detection)."""
        patterns = None
        pattern_mode = None
        if config:
            pat_config = config.get("control_system", {}).get("patterns")
            if pat_config:
                patterns = pat_config
                pattern_mode = pat_config.get("mode")
        detected = detect_control_system_operations(
            code, patterns=patterns, pattern_mode=pattern_mode
        )
        has_writes: bool = detected["has_writes"]
        return has_writes

except ImportError:

    def has_write_patterns(code: str, config: dict | None = None) -> bool:
        """Check if code contains control system write patterns (fallback)."""
        patterns = list(_FALLBACK_WRITE_PATTERNS)
        if config:
            pat_config = config.get("control_system", {}).get("patterns", {})
            custom = pat_config.get("write")
            mode = pat_config.get("mode", "extend")
            if custom:
                if mode == "override":
                    patterns = list(custom)
                else:
                    patterns.extend(p for p in custom if p not in patterns)
        return any(re.search(p, code) for p in patterns)


def build_approval_output(
    detail: str, hook_input=None, read_record=None, updated_input=None, header=((), ())
) -> dict:
    """The ask envelope of one of OSPREY's own prompts, once its records are filed.

    An application's ask is put together by :func:`_app_ask`. The text of both is
    built by :func:`_ask_envelope`, and always before the records, so an ask whose
    text cannot be built leaves none.

    *header* is the second row, a pair: the names the call goes by, which are cut
    where the row has no room, and the facts of it, such as the switch's position
    or the policy, which never are. *detail* is what the person decides on and
    starts in the third (:func:`osprey_hook_log.approval_text`).

    The record is read ONCE here and handed to both consumers: the line the
    human reads and the stamp the server later cross-checks have to be the same
    claim, and two reads of a file another process is writing are two claims.

    *read_record* extends that guarantee to the whole prompt. A describer that
    also names a target — the plan lane a queue operation binds to, the
    destination of a switch — is handed the same reader, so one prompt describes
    one read of the record rather than two reads a switch could land between.
    Left unset, this resolves its own, exactly as before.

    *updated_input*, when given, is the whole input the approved call runs
    with, sent as ``updatedInput`` beside the ask; left unset, the call runs
    with the input the agent sent.

    The ask stamp is not written here: :func:`_emit_ask` writes it once the
    envelope has reached the harness, from the binding this hook computed.
    """
    record = (read_record or _record_reader(hook_input))()
    output = _ask_envelope(header, detail, hook_input, record, updated_input)
    _stamp_write_approval(hook_input, record)
    _record_ask(hook_input)
    return output


def _ask_envelope(
    header, detail, hook_input, record, updated_input=None, warning=None, cut=None
) -> dict:
    """The ask envelope alone, with the target identity line in its text's first row.

    No stamp and no audit entry. Every ask this hook emits gets its text here,
    which is why the identity line is added here and not per branch: a line that
    is assembled per branch is a line that eventually goes missing from one of
    them, and the absence of a `Target:` line is indistinguishable from a target
    that is not the machine. It shares the headline's row so a long enrichment
    block (a full queue listing, a plan's source) cannot push it out of view.

    *warning* and *cut* are :func:`osprey_hook_log.approval_text`'s.
    """
    specific: dict = {
        "hookEventName": "PreToolUse",
        "permissionDecision": "ask",
        "permissionDecisionReason": approval_text(
            header,
            detail,
            "Review the operation above and approve to proceed.",
            target_line=_target_line(hook_input, record=record),
            warning=warning,
            cut=cut,
        ),
    }
    if updated_input is not None:
        specific["updatedInput"] = dict(updated_input)
    return {"hookSpecificOutput": specific}


#: The prefix of the input fields the approval prompt binds a call to.
APPROVED_FIELD_PREFIX = "approved_"


def _emit_ask(
    output,
    hook_input,
    approved=None,
    review_id=None,
    position=None,
    review=None,
    ask_state=None,
) -> None:
    """Send the ask envelope, then leave its stamp.

    The stamp is written only after the envelope is flushed to the harness, so
    a stamp carrying ``approved_*`` fields exists only for an ask the harness
    received. *approved* is the binding this hook computed for the call; an
    ``approved_*`` key the agent sent and the hook did not set never reaches
    the stamp.

    *review_id* is the review notebook's artifact id, when the ask has one.
    *position* is the switch position a governed ask was put under.

    *review* holds what the code review ahead of this prompt found, as the
    fields the executor reads back (see "Code review ahead of the prompt").

    *ask_state* is an application ask's (:func:`_app_ask`).
    """
    json.dump(output, sys.stdout)
    sys.stdout.flush()
    _stamp_ask(
        hook_input,
        approved=approved,
        review_id=review_id,
        position=position,
        review=review,
        ask_state=ask_state,
    )


def _record_ask(hook_input, ask_state=None):
    """Put this ask in the deployment's audit ledger, and never cost the prompt.

    Every ask but one the write switch answered is filed here, once its text is
    built. The entry names the tool rather than the prose, and in its detail an
    application ask's *ask_state*.

    The reason is the same for all of them — an approval policy asked a human.
    Which policy did so is a debug fact and stays on the debug line; the ledger
    answers who was asked to approve what.
    """
    # the audit trail must never cost the prompt
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_ASK,
            subject=(hook_input or {}).get("tool_name", ""),
            reason="approval_required",
            detail=f"ask_state={ask_state}" if ask_state else None,
        )


def _read_record_once(hook_input=None):
    """The deployment's control context, or ``None`` \u2014 and never an exception.

    :func:`_target_line` already degrades to the baseline line on any trouble;
    this is the same tolerance moved one level up, so that hoisting the read out
    of it cannot turn an unreadable state directory into a prompt that fails to
    render at all.
    """
    try:
        return _session_state_record(hook_input)
    except Exception:
        return None


def _record_reader(hook_input=None):
    """A callable resolving the deployment's control context AT MOST once.

    Threading a reader rather than a record is what lets one prompt describe one
    read without making a prompt that needs no record pay for one. Every ask
    names the recorded control target, but a single-lane deployment's queue prompt has
    no lane to resolve and must not read the state directory a second time —
    nor, before the ask is even assembled, a first time.

    The cell is per call of this function, so nothing outlives the prompt: a
    hook process renders one prompt, and a memo any wider would hand a later
    call an answer taken before a switch it should have seen.
    """
    cell: list = []

    def read():
        if not cell:
            cell.append(_read_record_once(hook_input))
        return cell[0]

    return read


def build_allow_output() -> dict:
    """Explicit allow decision — overrides static permission lists.

    In headless dispatch runs (``OSPREY_DISPATCH_RUN=1``, set by the dispatch
    worker) this returns ``{}`` — no decision — instead. An explicit allow
    would override the dispatch worker's per-trigger allowlist hook (CLI
    hook aggregation is not deny-dominates), silently widening a sandboxed
    run's tool surface. With no decision emitted, the call falls through to
    the permission flow, where the worker's own callback rules. Ask and deny
    outputs are unaffected.
    """
    if os.environ.get("OSPREY_DISPATCH_RUN") == "1":
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
        }
    }


# Canonical lowercase session UUID — must equal the grammar of
# ``osprey.interfaces.web_terminal.session_key._SESSION_KEY_RE`` (the hub 422s
# any other ``transcript_id``); mirrored here because the hook adds no import.
_FOCUS_TRANSCRIPT_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# Must equal ``WATCHDOG_SESSION_PREFIX`` in ``osprey.interfaces.web_terminal``.
_WATCHDOG_SESSION_PREFIX = "watchdog-"


def _focus_transcript(session_id) -> str | None:
    """The session an automatic focus belongs to, or ``None`` for an unscoped focus.

    Only a canonical session UUID qualifies, and never inside a dispatch run
    (``OSPREY_DISPATCH_RUN_ID`` set, or ``OSPREY_DISPATCH_RUN == "1"``) or a
    watchdog-prefixed terminal session: those runs belong to no operator session.
    """
    if not isinstance(session_id, str) or _FOCUS_TRANSCRIPT_ID.fullmatch(session_id) is None:
        return None
    if os.environ.get("OSPREY_DISPATCH_RUN_ID") or os.environ.get("OSPREY_DISPATCH_RUN") == "1":
        return None
    if (os.environ.get("OSPREY_TERMINAL_SESSION") or "").startswith(_WATCHDOG_SESSION_PREFIX):
        return None
    return session_id


def _focus_artifact(gallery_base_url: str, artifact_id: str, session_id=None) -> None:
    """Fire-and-forget POST to bring an artifact into focus in the gallery.

    Carries ``Authorization: Bearer <OSPREY_PANEL_TOKEN>`` whenever that
    variable holds a non-blank value in the hook's inherited environment — the
    web terminal exports it into the agent it launches, so the hook picks it up
    without reading a file or importing anything. When it is unset, empty or
    whitespace-only no ``Authorization`` header is sent at all, which is the
    unauthenticated loopback POST this call has always been, and which matches
    how ``mcp_server.http._panel_auth_headers`` reads the same carrier.

    The focus is sent as ``automatic``: no one asked for it, so a layout that
    already shows the call another way (the chat's approval card) may
    leave its own selection alone.

    *session_id* is the hook payload's ``session_id``: it is sent as
    ``transcript_id`` when :func:`_focus_transcript` accepts it, so the focus
    lands in that session only; otherwise the focus goes unscoped.

    Non-fatal: silently swallows errors so focus failures never block approval.
    A gallery that refuses the call — 401 included — is a focus failure like any
    other and is swallowed the same way.
    """
    try:
        import urllib.request

        body = {"artifact_id": artifact_id, "automatic": True}
        transcript = _focus_transcript(session_id)
        if transcript is not None:
            body["transcript_id"] = transcript
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        token = (os.environ.get("OSPREY_PANEL_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            f"{gallery_base_url}/api/focus",
            data=data,
            headers=headers,
            method="POST",
        )
        urllib.request.urlopen(req, timeout=2)
    except Exception:
        pass


def _layout_port(slot: str, config: dict) -> int | None:
    """The port one layout slot takes at *config*'s own ``deployment.port_base``.

    This hook's single derivation of a framework default port, and the reason
    no port number is written out below. A deployment names the first port of
    its block once, and every framework port is that base plus a fixed offset;
    a number frozen here would address whichever deployment happened to be on
    the default base, which on a host running two is the wrong one.

    The import is lazy and guarded for the same reason every other ``osprey``
    import in this file is: the hook is rendered into a project that may run it
    under a different interpreter than the one OSPREY is installed in.
    ``osprey.port_layout`` is a stdlib-only leaf, so where osprey *is*
    importable this costs nothing and cannot cycle.

    Args:
        slot: Layout slot name, as ``osprey.port_layout.LAYOUT`` spells it —
            ``"bluesky"`` for the plan bridge, ``"artifact"`` for the gallery.
        config: The loaded ``config.yml`` mapping, which is what carries
            ``deployment.port_base``.

    Returns:
        ``base + offset`` for the slot, or ``None`` when ``osprey`` is not
        importable here. ``None`` means "this hook cannot know the address",
        and every caller treats that the way it treats a bridge that does not
        answer — it renders less detail, never an error.
    """
    try:
        from osprey.port_layout import default_port, resolve_port_base

        return default_port(slot, base=resolve_port_base(config))
    except Exception:
        return None


def _resolve_bridge_url(config: dict) -> str:
    """Resolve the Bluesky bridge base URL: env wins outright over config.yml.

    Resolution order mirrors `osprey.bluesky_bridge_connection.bridge_url_from_config`
    exactly: ``BLUESKY_BRIDGE_URL`` env var, then ``bluesky.bridge_url`` in
    config.yml, then the port the deployment publishes its bridge on
    (``services.bluesky.port``, dialed on loopback), then the ``bluesky`` slot
    at *this config's own* port base — the port the build would have published
    had it written the key. That last step is a derivation rather than a
    constant on purpose: on a host running two deployments, a frozen default
    would dial the other one's bridge.

    That order is duplicated here deliberately — this hook runs standalone, in
    a different process and possibly a different venv, and cannot import the
    module that owns it — so a change there is a change here.

    Args:
        config: The loaded ``config.yml`` mapping.

    Returns:
        The base URL, trailing slash stripped, or ``""`` when no address can be
        derived at all — which takes every step above failing at once: no
        ``BLUESKY_BRIDGE_URL``, no ``bluesky.bridge_url``, no
        ``services.bluesky.port``, and an ``osprey`` this interpreter cannot
        import to take the layout from. The bridge calls are fail-open, so an
        empty base reads as "the bridge said nothing"; the lane resolver turns
        it into the ``None`` that renders the unaddressable-lane line.
    """
    full = os.environ.get("BLUESKY_BRIDGE_URL")
    if full:
        return full.rstrip("/")
    bluesky = config.get("bluesky") or {}
    url = bluesky.get("bridge_url") if isinstance(bluesky, dict) else None
    if url:
        return str(url).rstrip("/")
    services = config.get("services") or {}
    block = services.get("bluesky") if isinstance(services, dict) else None
    port = block.get("port") if isinstance(block, dict) else None
    if not port:
        port = _layout_port("bluesky", config)
    return f"http://127.0.0.1:{port}" if port else ""


def _bridge_get_json(base_url: str, path: str, timeout: float = 3.0):
    """GET ``path`` off the bridge and return parsed JSON, or `None` on ANY failure.

    Fail-open (same pattern as `_focus_artifact` below): an unreachable
    bridge, a 404, a network hiccup, or a malformed response must never block
    the approval prompt — every caller here treats `None` as "render
    less detail", never as a reason to raise.
    """
    try:
        import urllib.request

        req = urllib.request.Request(f"{base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except Exception:
        return None


def _bridge_post_json(base_url: str, path: str, body, timeout: float):
    """POST *body* as JSON to ``path`` and return the parsed answer, or `None`.

    The write-shaped sibling of `_bridge_get_json`, and fail-open in exactly
    the same way: every failure — unreachable bridge, non-2xx, unparseable
    answer, a body that will not serialize — is `None`, which every caller
    renders as "unavailable" rather than raising.
    """
    try:
        import urllib.request

        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except Exception:
        return None


def _sanitize_label(text) -> str:
    """Escape control characters in an agent-influenced single-line label.

    `plan_name` (and every channel name and setpoint the pre-flight relays
    beside it) originate from a plan file's ``PLAN_METADATA`` and from the
    parameters an agent staged — unconstrained strings for a session-tier,
    agent-authored plan — and reach this prompt RAW: the
    bridge's `PATCH /draft` gates `plan_name` only by registry membership, never
    by character content, and `PlanMetadata.name` carries no character
    constraint. An embedded newline would otherwise forge a fake enrichment line
    (e.g. a spoofed "Validation status: PASSED") on the human approval prompt.
    The prompt renderer's control-character escaper turns every control, format
    character (a bidi override, a zero-width mark), line or paragraph separator
    and private-use code point into a visible ``\\x`` token carrying its
    codepoint, which keeps every label on one line, in the order it was
    written, and makes any tampering legible to the approver rather than silently
    dropped. Without the renderer beside this hook, every character outside
    printable ASCII is escaped instead — stricter, never weaker. The `Plan
    source` block is deliberately NOT run through this — it is rendered verbatim
    (and clearly delimited) so the approver sees the real, possibly multi-line,
    plan body.
    """
    if _prompt_render is not None:
        return str(_prompt_render.escape_control(text))
    return "".join(
        ch if " " <= ch <= "~" else spelled_out(ch) for ch in escape_backslashes(str(text))
    )


# ---------------------------------------------------------------------------
# Identity: which control-system target this approval would act on
# ---------------------------------------------------------------------------
# One line, on every prompt, answering the question no tool argument answers:
# is this deployment pointed at the real machine or at a simulation? It is read
# EXCLUSIVELY from the control-context record and the metadata the deployment's
# own controls servers publish beside it. The
# rendered config.yml is in this hook's hand throughout and is deliberately not
# consulted: config states what the deployment STARTS as, so on a session that
# switched at run time it would produce a confident, stale, wrong safety claim —
# and a wrong `Target:` line is worse than none, because nobody audits a line
# that looks answered.

#: Rendered whenever the target cannot be resolved: no switch capability in this
#: render, no record written yet, no controls server running to say what the
#: target IS, or a corrupt record. The wording is fixed — operators and tests both key off it —
#: and it is never omitted, because a missing line reads as "not the machine".
_TARGET_BASELINE_LINE = "Target: deployment baseline (state unavailable)"


#: The words each machine kind is spoken of by on this prompt, keyed by the
#: kind the twin's :func:`published_target_kind` answers. A restated copy of
#: ``osprey_connectors.write_target.KIND_BANNERS`` (C-WORDS, D4) — this hook is
#: deployed standalone and cannot import it, so a test pins the two — and
#: deliberately NOT the refusal words (``KIND_WORDS``), which complete a
#: refusal sentence rather than name a machine.
_KIND_WORDS = {
    "real": "Live — writes move hardware",
    "rehearsal": "Rehearsal — nothing moves",
    "virtual": "Virtual — nothing moves",
}

#: The warning a switch toward the real machine carries, in the real machine's
#: words: every write approved after it moves hardware.
_REAL_SWITCH_WARNING = (
    "⚠  THIS SWITCH POINTS THE SESSION AT THE REAL MACHINE — every write "
    "approved afterwards moves real hardware."
)


def _target_kind(target, hook_input=None):
    """The target kind of *target*, from the twin's C-KIND reader only.

    Never the label string: a label is display text a writer minted, a second
    source that can disagree with the one every other surface reads. The
    reader answers ``rehearsal`` only for this deployment's own stand-in, as a
    live controls server publishes it or, with no report naming it, as the
    configuration shows it; every other answer — a ``standin`` pointing anywhere else, no
    readable configuration, a name the reader does not know — is ``real``, so
    the one direction a wrong answer can go is towards the louder words.
    """
    kind = _target_state.published_target_kind(target, hook_input=hook_input)
    return kind if kind in _KIND_WORDS else "real"


#: "the caller did not pass a record", which is a different thing from a caller
#: passing the ``None`` that means "no record resolved".
_UNREAD = object()

#: Short name of the tool whose approvals are stamped. A literal for the same
#: reason the describer tables' keys are: this hook is deployed standalone and
#: cannot import the name the controls server registers.
_CHANNEL_WRITE_TOOL = "channel_write"

#: Stamp files live beside the control-context record, under a prefix neither
#: that record's name nor the server-report glob (``server_*.json``) can match —
#: a stamp must never be mistaken for a server's report by the reader here or
#: the sweeper on the writer's side.
WRITE_APPROVAL_PREFIX = "write_approval_"
WRITE_APPROVAL_SUFFIX = ".json"

#: The session component of a stamp's file name when there is no audit session
#: to name — a bare ``claude``, a dispatch worker, anything the web terminal did
#: not spawn. A word rather than a hash so it cannot collide with one: every
#: session that exists hashes to sixteen hex digits.
WRITE_APPROVAL_SESSIONLESS_SLUG = "anon"

#: How long a stamp stays on disk. Long enough that a human can think before
#: clicking, short enough that the directory does not accumulate one file per
#: write for the life of a deployment. Expiry is housekeeping only: the server
#: matches a stamp by payload, so an expired one that survives is still correct.
WRITE_APPROVAL_TTL_S = 3600.0

#: Ask stamps: one per ask, named by the call's tool-use id, beside the
#: write-approval stamps and under a prefix neither they nor a server report
#: can match. Consumed when the harness reports the call ran, closed as
#: ``denied`` at the end of the turn that did not run it.
APPROVAL_ASK_PREFIX = "approval_ask_"
APPROVAL_ASK_SUFFIX = ".json"

#: The approver a stamp names when the switch's position approved the call.
APPROVER_WRITE_SWITCH = "write_switch"

#: The position word that lets a governed call run with nobody asked.
_POSITION_ASKED = "asked"
_POSITION_ALLOWED = "allowed"

#: How long an unanswered ask stamp stays on disk. A turn that is interrupted
#: fires no ``Stop``, so its stamps are closed at the next ``Stop`` of the same
#: conversation; a conversation that never stops again leaves its ask record
#: standing alone, and the stamp is pruned after this long.
APPROVAL_ASK_TTL_S = 86400.0

#: The shape a tool-use id must have to name an ask stamp, restated from
#: ``osprey.audit.call`` (the hook cannot import it).
_APPROVAL_TOOL_USE_ID = re.compile(r"\A[A-Za-z0-9_-]{1,128}\Z")


def write_approval_key(tool_input) -> str | None:
    """Correlate a prompt with the tool call it will authorize, or ``None``.

    The key is a SHA-256 over the canonical JSON of ``operations`` and
    ``confirm`` — every parameter the tool accepts. The payload is the key
    because it is what the operator was shown: a stamp keyed on it cannot vouch
    for a call carrying different arguments. The tool's own
    parameter names are the spelling of that payload, which is why the legacy
    single-channel shape (``channel``/``value``, which the tool does not
    accept) is deliberately not stamped.

    ``None`` whenever no key can be formed, which the caller renders as "do not
    stamp": no comparison is a far better failure than a wrong comparison.

    The server restates this derivation in its own module. That duplication is
    the same one the state-file path contract already carries — hooks run
    outside the osprey venv and cannot import it — and the two spellings are
    pinned against each other by a test.
    """
    if not isinstance(tool_input, dict):
        return None
    operations = tool_input.get("operations")
    if not isinstance(operations, list) or not operations:
        return None
    try:
        payload = json.dumps(
            {
                "operations": operations,
                "confirm": tool_input.get("confirm"),
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def write_approval_session_slug(session) -> str:
    """The file-name component that keeps one session's stamps off another's.

    A hash rather than the session id itself, because that id is a
    ``kernel:<uuid>`` or whatever the web terminal minted and has never been
    constrained to characters a file name may carry. Sixteen hex digits is
    plenty to separate the handful of sessions one checkout ever holds at once,
    and the server derives the same slug from its own ``posture_session()``.

    A process with no session gets :data:`WRITE_APPROVAL_SESSIONLESS_SLUG`, so
    every session-less render of the same write lands on ONE file. That
    collision is deliberate and benign: nothing distinguishes one unattributed
    process from another — that is what having no audit session means — and the
    colliding payloads are equal by construction, since the name is the write's
    own hash and the binding comes from the one record they all read.
    """
    if not session:
        return WRITE_APPROVAL_SESSIONLESS_SLUG
    return hashlib.sha256(str(session).encode("utf-8")).hexdigest()[:16]


def write_approval_filename(session, key) -> str:
    """The name a stamp for *key*, rendered under *session*, is filed under.

    The server restates this derivation in its own module, for the same reason
    it restates the key: hooks run outside the osprey venv and cannot import it.
    A test drives the server's reader against a file only this function wrote,
    so the two spellings cannot drift apart without failing.
    """
    slug = write_approval_session_slug(session)
    return f"{WRITE_APPROVAL_PREFIX}{slug}_{key}{WRITE_APPROVAL_SUFFIX}"


def _channel_write_summary(tool_input) -> str:
    """``channel=value`` for every write in the call, or ``""`` if there is none.

    Both approval policies render the same list — one as the whole reason, one as
    a line under it — so the list is derived once. The legacy single-channel
    shape (``channel``/``value``) is folded in for display only: a prompt has to
    name what it was actually handed, whatever spelling the caller used.
    """
    channels = tool_input.get("operations", [])
    if not channels:
        ch = tool_input.get("channel")
        val = tool_input.get("value")
        if ch is not None:
            channels = [{"channel": ch, "value": val}]
    return ", ".join(
        f"{_sanitize_label(op.get('channel'))}={_sanitize_label(op.get('value'))}"
        for op in channels
    )


def _stamp_binding(record):
    """``(target, generation)`` for a stamp, both possibly ``None``.

    Normalized exactly as the server normalizes the same record: a target that
    is not a non-empty string, or a generation that is not an integer, makes the
    binding unknown *as a whole* rather than half-known. Both sides collapsing
    those cases the same way is what keeps "unpublished" a stable answer instead
    of an intermittent mismatch.
    """
    if not isinstance(record, dict) or _target_state is None:
        return None, None
    target = _target_state.selected_target(record)
    if not isinstance(target, str) or not target:
        return None, None
    try:
        return target, int(record["generation"])
    except (KeyError, TypeError, ValueError):
        return None, None


def _approval_stamps_in(directory, prefix) -> list[str]:
    """Every stamp file name under *prefix* in *directory*. Never raises.

    The one place a stamp kind is enumerated, so the prune pass and the
    queue-start null pass cannot come to disagree about which files are theirs.
    An unreadable directory is an empty list: a stamp nobody can see is a stamp
    nobody compares against, which is the safe half of this contract.
    """
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return [
        name for name in names if name.startswith(prefix) and name.endswith(WRITE_APPROVAL_SUFFIX)
    ]


def _write_stamp(path, payload) -> None:
    """Put *payload* at *path*, replaced whole through the ``osprey_safety_file`` helper.

    Another process reads these the moment they land, so one lands whole: a
    reader sees the stamp that was there before or this one, never half of
    either. Mode 0640, as every file in the control-state directory: the
    python executor reads it, possibly as another uid through the directory's
    group. Raises on an unwritable disk or a missing helper, which every caller
    swallows into "no stamp" — the one failure mode that costs a comparison
    rather than making a wrong one.
    """
    if _safety_file is None:
        raise OSError("osprey_safety_file is not installed beside the hooks")
    _safety_file.atomic_replace(
        Path(path), json.dumps(payload).encode("utf-8"), mode=0o640, sync="best_effort"
    )


def _prune_approval_stamps(directory, prefix, ttl_s: float = WRITE_APPROVAL_TTL_S) -> None:
    """Drop *prefix* stamps older than *ttl_s* seconds. Never raises.

    Parameterised by prefix because every stamp kind shares this directory, and
    by TTL because a kind's lifetime follows what it is for: a write-approval or
    queue-start stamp expires after :data:`WRITE_APPROVAL_TTL_S` — a human who
    has not clicked within the hour is no longer deciding about the state that
    was rendered to them — while an ask stamp waits for the end of its turn and
    keeps :data:`APPROVAL_ASK_TTL_S`.
    """
    cutoff = time.time() - ttl_s
    for name in _approval_stamps_in(directory, prefix):
        path = os.path.join(directory, name)
        try:
            if os.path.getmtime(path) < cutoff:
                os.unlink(path)
        except OSError:
            continue


def _stamp_write_approval(hook_input, record) -> None:
    """Record the binding a ``channel_write`` prompt is being rendered against.

    This closes the window the tool cannot see. Approval is enforced out here,
    before the server is called at all, so the server's earliest observation is
    its own entry — and between the moment this prompt is rendered and the
    moment the human clicks approve, a target switch can land. Writing the
    rendered binding down is what lets the server compare against what the human
    was actually shown rather than against a state it inherited.

    The stamp is keyed on three things — the target, the generation, and the
    audit session this prompt was rendered under. Two sessions sharing one
    agent-data root write into one directory, and an identical write payload
    would otherwise put one session's approval where the other's server looks
    for its own: the session goes into the file NAME so neither overwrites the
    other, and into the payload so a reading server can tell whose it is even
    if it does find it. A stamp that is not the reading server's is ignored by
    it, which costs that call its comparison and never produces a wrong one.

    Never raises, and never blocks the prompt: every failure — no reader, no
    resolvable state directory, an unwritable disk — simply leaves no stamp, and
    a missing stamp means the server does no comparison, exactly as it does for
    a project rendered before this existed.
    """
    try:
        if _target_state is None or not isinstance(hook_input, dict):
            return
        tool_name = str(hook_input.get("tool_name") or "")
        if builtin_tool_name(tool_name) != _CHANNEL_WRITE_TOOL:
            return
        key = write_approval_key(hook_input.get("tool_input"))
        if key is None:
            return
        directory = _target_state.resolve_state_dir(hook_input)
        if not directory:
            return
        os.makedirs(directory, exist_ok=True)
        _prune_approval_stamps(directory, WRITE_APPROVAL_PREFIX)

        target, generation = _stamp_binding(record)
        session = _target_state.session_key()
        path = os.path.join(directory, write_approval_filename(session, key))
        payload = {
            "tool": _CHANNEL_WRITE_TOOL,
            "key": key,
            "target": target,
            "generation": generation,
            "session": session,
            "rendered_at": time.time(),
        }
        _write_stamp(path, payload)
    except Exception:
        return


def _valid_tool_use_id(value):
    """*value* when it can name an ask stamp, else ``None``."""
    if isinstance(value, str) and _APPROVAL_TOOL_USE_ID.match(value):
        return value
    return None


def approval_ask_filename(tool_use_id) -> str:
    """The name the ask stamp for *tool_use_id* is filed under.

    The audit middleware restates this to read the stamp; a test drives it
    against a file only this function wrote.
    """
    return f"{APPROVAL_ASK_PREFIX}{tool_use_id}{APPROVAL_ASK_SUFFIX}"


def _approval_state_dir(hook_input):
    """The directory ask stamps live in, or ``None``. Never raises."""
    try:
        if _target_state is None:
            return None
        return _target_state.resolve_state_dir(hook_input) or None
    except Exception:
        return None


def _stamp_approver(position) -> str:
    """Who answers a call: the dispatch policy in a dispatch run, else the position or a human."""
    if os.environ.get("OSPREY_DISPATCH_RUN") == "1":
        return "dispatch_policy"
    return APPROVER_WRITE_SWITCH if position == _POSITION_ALLOWED else "human"


def _stamp_ask(
    hook_input, approved=None, review_id=None, position=None, review=None, ask_state=None
) -> None:
    """Leave the stamp that lets this ask's answer be recorded. Never raises.

    Keyed by the call's tool-use id, so the ``PostToolUse`` for that call finds
    it. It names the approver — the dispatch policy in a headless dispatch run,
    a human otherwise — and the permission mode the prompt was shown under. A
    missing stamp costs only the outcome record, never the prompt.

    *approved* holds the ``approved_*`` fields this hook computed for the
    call; the python executor reads them back before it starts a read-write
    run, and refuses a call whose own fields differ or that carries
    one the stamp does not hold.

    *review_id* names the review notebook the call's outcome settles.

    *position* is the switch position of a governed call, absent on any other
    ask. At ``allowed`` the answer is already known, so the stamp also carries
    ``answered_at``.

    *review* holds the code review's fields for the executor, when the prompt ran one.

    *ask_state* says whether a person was shown an application's prompt whole, and
    is absent on any other ask.
    """
    try:
        if not isinstance(hook_input, dict):
            return
        tool_use_id = _valid_tool_use_id(hook_input.get("tool_use_id"))
        if tool_use_id is None:
            return
        directory = _approval_state_dir(hook_input)
        if not directory:
            return
        os.makedirs(directory, exist_ok=True)
        _prune_approval_stamps(directory, APPROVAL_ASK_PREFIX, ttl_s=APPROVAL_ASK_TTL_S)
        payload = {
            "tool_use_id": tool_use_id,
            "tool": str(hook_input.get("tool_name") or ""),
            "session_id": hook_input.get("session_id"),
            "approver": _stamp_approver(position),
            "permission_mode": hook_input.get("permission_mode"),
            "asked_at": time.time(),
        }
        if position is not None:
            payload["position"] = position
        if position == _POSITION_ALLOWED:
            payload["answered_at"] = payload["asked_at"]
        if ask_state is not None:
            payload["ask_state"] = ask_state
        payload.update(
            (key, value)
            for key, value in (approved or {}).items()
            if key.startswith(APPROVED_FIELD_PREFIX)
        )
        if review_id:
            payload[REVIEW_ARTIFACT_KEY] = review_id
        payload.update(review or {})
        _write_stamp(os.path.join(directory, approval_ask_filename(tool_use_id)), payload)
    except Exception:
        return


def _read_stamp(path):
    """The stamp at *path* as a dict, or ``None``. Never raises."""
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _outcome_detail(stamp) -> str:
    """``approver=<a> mode=<m>`` from an ask stamp."""
    return f"approver={stamp.get('approver') or 'unknown'} mode={stamp.get('permission_mode')}"


#: What the model is told when an operator approved an ask and the call then ran,
#: or ran and failed. The model cannot see the prompt it was approved at, so this
#: line is the only record of the approval it is given.
APPROVED_CALL_NOTE = "The operator approved this call at the approval prompt before it ran."

#: The permission modes in which the CLI puts a hook's ask in front of a person:
#: `default`, which the web terminal runs its agent in, and `auto`, in which the
#: CLI's classifier answers only the calls no hook asks about. Under any other
#: mode the hook cannot tell that a person answered: it refuses a confirm tool,
#: and it claims no approval by a person. `approval_record.py` restates the set.
_PROMPTED_PERMISSION_MODES = frozenset({"default", "auto"})

#: hook_config.json's key for the tool groups whose approval may stand for a session.
SESSION_ASK_GROUPS_KEY = "session_ask_groups"


def _is_session_ask_tool(tool_name):
    """Whether *tool_name* is in one of the render's session-approvable groups.

    A malformed list names nothing, so the call keeps its ordinary ask.
    """
    groups = load_hook_config().get(SESSION_ASK_GROUPS_KEY)
    if not isinstance(groups, list):
        return False
    for group in groups:
        tools = group.get("tools") if isinstance(group, dict) else None
        if isinstance(tools, list) and tool_name in tools:
            return True
    return False


#: The audit ``detail`` of a call the switch approved.
_SWITCH_APPROVED_DETAIL = f"approver={APPROVER_WRITE_SWITCH} position={_POSITION_ALLOWED}"


def _approved_call_note(stamp) -> str | None:
    """The note for a call a person approved at its prompt, or ``None``.

    The stamp names the approver. A dispatch run's asks are answered by the
    dispatch worker's policy and no operator is asked, so the note, which names
    one, is withheld there.
    """
    if stamp.get("approver") != "human":
        return None
    if stamp.get("permission_mode") not in _PROMPTED_PERMISSION_MODES:
        return None
    return APPROVED_CALL_NOTE


def _record_executed(hook_input) -> str | None:
    """File ``approved`` for an asked call the harness reports ran. Never raises.

    Fired on ``PostToolUse`` and ``PostToolUseFailure`` alike: a call that ran
    and failed was still approved. No stamp means the call was never asked, and
    nothing is filed. Returns the note the model should read about the approval,
    or ``None``.
    """
    try:
        tool_use_id = _valid_tool_use_id(hook_input.get("tool_use_id"))
        directory = _approval_state_dir(hook_input)
        if tool_use_id is None or not directory:
            return None
        path = os.path.join(directory, approval_ask_filename(tool_use_id))
        stamp = _read_stamp(path)
        if stamp is None:
            return None
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_APPROVED,
            subject=hook_input.get("tool_name") or stamp.get("tool") or "",
            reason="executed",
            detail=_outcome_detail(stamp),
            tool_use_id=tool_use_id,
        )
        outcome = "failed" if hook_input.get("hook_event_name") == "PostToolUseFailure" else "ran"
        _settle_review(stamp, outcome)
        with contextlib.suppress(OSError):
            os.unlink(path)
        return _approved_call_note(stamp)
    except Exception:
        return None


def _emit_outcome_note(event, note) -> None:
    """Hand *note* to the model as ``additionalContext`` on the outcome event. Never raises.

    ``additionalContext`` on ``PostToolUse`` and ``PostToolUseFailure`` reaches
    the model with its next request. It carries no decision, so the harness's
    flow is unchanged.
    """
    with contextlib.suppress(Exception):
        json.dump(
            {"hookSpecificOutput": {"hookEventName": event, "additionalContext": note}},
            sys.stdout,
        )
        sys.stdout.flush()


def _close_unanswered_asks(hook_input) -> None:
    """File ``denied`` for every ask of this conversation that never ran. Never raises.

    ``denied`` in the ledger means exactly this: the call was asked, and it had
    not run by the end of the turn — a human "No" or an interrupt. The harness's
    own ``tool_decision`` telemetry event (``source`` ``user_reject`` or
    ``user_abort``) is where the two part. Only stamps whose conversation id is
    this ``Stop``'s are closed; another conversation sharing the directory keeps
    its own.
    """
    try:
        session_id = hook_input.get("session_id")
        directory = _approval_state_dir(hook_input)
        if not session_id or not directory:
            return
        for name in _approval_stamps_in(directory, APPROVAL_ASK_PREFIX):
            path = os.path.join(directory, name)
            stamp = _read_stamp(path)
            if stamp is None or stamp.get("session_id") != session_id:
                continue
            # Nobody declined a call the switch approved: it was approved and
            # did not run.
            by_switch = stamp.get("approver") == APPROVER_WRITE_SWITCH
            emit_audit(
                "approval",
                hook_input,
                decision=AUDIT_DECISION_APPROVED if by_switch else AUDIT_DECISION_DENIED,
                subject=stamp.get("tool") or "",
                reason="not_executed",
                detail=_SWITCH_APPROVED_DETAIL if by_switch else _outcome_detail(stamp),
                tool_use_id=stamp.get("tool_use_id"),
            )
            _settle_review(stamp, "not_run")
            with contextlib.suppress(OSError):
                os.unlink(path)
    except Exception:
        return


def _session_state_record(hook_input=None):
    """The deployment's control context as this prompt sees it, or ``None``.

    A one-line delegation to the reader's :func:`read_target_view`: the
    control-context record — which target the deployment is on, at which
    generation — with the per-target metadata the live controls servers publish
    folded onto it, so the identity line, the switch-destination preview and
    the lane lines all describe ONE read. This hook deliberately holds no copy
    of those rules: a second read assembled here would eventually differ from
    the reader's, and a prompt that named a machine the gate does not is worse
    than a prompt that names none.

    ``None`` for every baseline outcome, for a render with no reader, and on any
    trouble at all; the caller renders the explicit baseline or "cannot be
    previewed", and the approval still reaches the human.
    """
    state = _target_state
    if state is None:
        return None
    return state.read_target_view(hook_input)


def _target_identity_phrase(record: dict | None, target: str, hook_input=None) -> str | None:
    """How one target is SPOKEN OF on this prompt, or ``None`` if it cannot be.

    The single place the identity phrasings live, because more than one surface
    names a target: the ``Target:`` line names the deployment's, and the
    plan-lane lines name the target a lane is wired to. A second spelling of a
    machine's words would eventually drift from this one, and two different
    phrasings for one machine on one prompt is exactly the ambiguity the line
    exists to remove.

    The words come from the machine KIND (:func:`_target_kind`), never from the
    writer's label: the rehearsal reads "Rehearsal
    — nothing moves" only while the stand-in really is this deployment's, and a
    ``standin`` pointing anywhere else reads as the real machine.

    ``None`` means no live server publishes anything about *target*, so every
    caller renders its own explicit "unknown" instead of naming a machine no
    running process stands behind.
    """
    if _target_state is None or record is None or not target:
        return None
    meta = _target_state.target_metadata(record, target)
    if not isinstance(meta, dict):
        return None
    kind = _target_kind(target, hook_input)
    label = _KIND_WORDS[kind]
    if kind == "virtual":
        return label
    # The endpoint is the role the writer selected, republished whenever it
    # changes, and rendered verbatim: picking a role here would be a second
    # opinion about which gateway this deployment actually holds.
    endpoint = _sanitize_label(meta.get("endpoint") or "endpoint not recorded")
    return f"{label} ({endpoint})"


def _target_line(hook_input=None, record=_UNREAD) -> str:
    """Name the target this approval would act on, in one line that always renders.

    On EVERY ask, not only writes: an approver deciding about a queue start, a
    patch or an execution has to know where the session points, and a line that
    appears only on some prompts teaches them to read its absence as safe.

    *record* lets a caller that has already resolved the control context pass it
    in, so the line and the write-approval stamp describe one read rather than
    two. Left unset, the context is resolved here exactly as before.

    Fail-open like the rest of this hook — every failure, including the reader
    module being absent from an older render and a record whose identity field
    this hook cannot read, degrades to :data:`_TARGET_BASELINE_LINE` rather than
    raising or guessing.
    """
    try:
        state = _target_state
        if record is _UNREAD:
            record = _session_state_record(hook_input)
        if record is None:
            return _TARGET_BASELINE_LINE
        phrase = _target_identity_phrase(record, state.selected_target(record), hook_input)
        if phrase is None:
            return _TARGET_BASELINE_LINE
        return f"Target: {phrase}"
    except Exception:
        return _TARGET_BASELINE_LINE


def _describe_control_target_set(
    tool_input, _config, hook_input=None, read_record=None
) -> list[str]:
    """Render where a prospective target switch would leave the session.

    The identity line above names where the session is NOW; for a switch, where
    it would be is the whole decision, so this names the destination's machine
    kind in the identity line's words, the endpoint it would hold, and the channel the switch will probe to prove
    the destination is really there.

    Everything comes from the same control context as the identity line, and —
    when the caller hands one over — from the same READ of it, so the "where you
    are" line and the "where you would be" lines below it cannot straddle a
    switch that landed mid-prompt. Its per-target metadata is read
    schema-tolerantly: a server that does not publish a probe channel for this
    destination simply yields no probe line, rather than an empty one or an
    exception.
    """
    destination = tool_input.get("target")
    if not isinstance(destination, str) or not destination.strip():
        return ["Destination: not named in this call — the switch would be refused."]
    # The raw value is what the metadata is keyed by; the escaped copy is what
    # this prompt prints. Sanitizing before the lookup would turn a hostile
    # target name into a silent miss instead of a visible one.
    destination = destination.strip()
    shown = _sanitize_label(destination)

    record = (read_record or _record_reader(hook_input))()
    if record is None:
        return [
            f"Destination: {shown} — cannot be previewed (state unavailable). "
            f"Approval is not blocked; this prompt simply cannot show the endpoint "
            f"the switch would land on."
        ]

    meta = _target_state.target_metadata(record, destination)
    if meta is None:
        return [
            f"Destination: {shown} — no controls server records metadata for it. "
            f"Approval is not blocked; the endpoint cannot be shown."
        ]

    lines = []
    # The destination's words come from its kind, exactly as the identity
    # line's do, so "where you are" and "where you would be" name one machine
    # one way. Only the real machine carries the warning: the rehearsal moves
    # nothing, and the simulator is not the alarming direction.
    kind = _target_kind(destination, hook_input)
    if kind == "real":
        lines.append(_REAL_SWITCH_WARNING)
    label = _KIND_WORDS[kind]
    endpoint = _sanitize_label(meta.get("endpoint") or "endpoint not recorded")
    lines.append(f"Destination: {label} ({endpoint})")
    probe = meta.get("probe_channel")
    if probe:
        lines.append(f"Destination probe channel: {_sanitize_label(probe)}")
    return lines


#: Tool short name -> describer, for tools whose approval detail comes from the
#: control context rather than from the bridge. A table of its own rather than an
#: entry in `_QUEUE_DESCRIBERS` further down, because the two groups answer from
#: different places: these tools are described entirely from the state the
#: deployment's own processes write, while the queue tools describe a bridge they
#: reach over HTTP. Both tables' describers take the same three arguments —
#: resolving that state means resolving the repo root, and the hook payload's
#: ``cwd`` is part of that derivation.
#:
#: The key is a literal for the same reason the queue table's keys are — this
#: hook is deployed standalone and cannot import the name the controls server
#: registers. It stays inert until that tool actually reaches this hook.
_TARGET_DESCRIBERS = {
    "control_target_set": _describe_control_target_set,
}


def _describe_manual_fire(tool_input, _config, _hook_input=None, _read_record=None) -> list[str]:
    """Name the trigger a manual fire would start, and the payload it carries.

    The tool name alone says a job would start; it does not say which one, and
    the approver cannot be asked to take that from the agent's own message. The
    trigger name is the whole of the decision here, so it is read straight from
    the call being approved rather than from anywhere that could answer for a
    different one.

    Nothing is fetched. The dispatcher is reached through the terminal's panel
    proxy on a token this hook does not hold, so what the trigger is wired to
    do, and whether it is enabled at all, are the dispatcher's answers to give
    when the fire arrives. Naming the call is what this prompt can state
    truthfully.
    """
    name = tool_input.get("name")
    if not isinstance(name, str) or not name.strip():
        return ["Trigger: not named in this call — nothing would be dispatched."]

    lines = [f"Trigger: {_sanitize_label(name.strip())}"]
    payload = tool_input.get("payload")
    if payload:
        lines.append(f"Payload: {_sanitize_label(json.dumps(payload, default=str))}")
    return lines


def _describe_pause_job(tool_input, _config, _hook_input=None, _read_record=None) -> list[str]:
    """Name the optimizer job a pause would stop, from the call alone."""
    job = _sanitize_label(str(tool_input.get("job_id")))
    return [
        f"Pause optimizer job {job}: the machine stays at the last point it evaluated, "
        "and only a person can resume it."
    ]


def _describe_cancel_job(tool_input, _config, _hook_input=None, _read_record=None) -> list[str]:
    """Name the optimizer job a cancel would end, and that it cannot be undone."""
    job = _sanitize_label(str(tool_input.get("job_id")))
    return [
        f"Cancel optimizer job {job}: this cannot be undone, on_complete does not run, "
        "and the machine keeps the last setpoints written, which can lie between two points."
    ]


#: Tool short name -> describer, for tools described from the CALL rather than
#: from anything this hook would have to reach for. A third table beside the two
#: above because that is the distinction that decides what a describer may
#: claim: these render the arguments being approved and nothing else, where the
#: others answer from the control context or from the bridge.
#:
#: The key is a literal for the same reason the other tables' keys are — this
#: hook is deployed standalone and cannot import the name the dispatcher
#: registers.
_CALL_DESCRIBERS = {
    "manual_fire": _describe_manual_fire,
    "pause_job": _describe_pause_job,
    "cancel_job": _describe_cancel_job,
}


def _revision_match_line(pinned, current_revision) -> str:
    """One line stating whether the live draft still matches the pinned revision.

    `queue_add` pins the `draft_revision` the agent staged; the human
    approving the enqueue must see whether the shared draft has moved on since
    then. A match is stated plainly; any mismatch (including a missing pin)
    renders LOUD and warns that what follows is the *current* draft, not
    necessarily what the agent saw.
    """
    shown_pin, shown_current = (
        "None" if revision is None else _prompt_text(revision)
        for revision in (pinned, current_revision)
    )
    if pinned is not None and current_revision == pinned:
        return f"Draft revision {shown_current} — matches pinned revision {shown_pin}."
    return (
        f"⚠  DRAFT CHANGED since the agent pinned revision {shown_pin} "
        f"— the shared draft is now at revision {shown_current}. What follows "
        f"is the CURRENT draft, not necessarily what the agent staged."
    )


# ---------------------------------------------------------------------------
# Pre-flight: what a launch would actually move, before the human decides
# ---------------------------------------------------------------------------
# `POST /plans/{name}/preview` walks the plan without a RunEngine consuming it
# and answers with the channels the plan declares, the setpoints it would drive
# them to, and every channel write the launch makes, per channel. It is TOTAL —
# always HTTP 200, always the same keys — so this hook branches on `ok` alone and
# renders either the walk or the reason there is none. The block it renders is
# the hazard line (the walk's write total for this launch, never the plan's
# static `writes` flag), the declared channels, the writes list and the
# trajectory. Nothing here may block, delay unboundedly, or fail an approval
# prompt: an approver who cannot see the trajectory still has to be able to
# decide.

# How many channels the writes list names individually. The rest are counted on
# one line with their writes, so the hazard line's total stays checkable.
_WRITES_LISTED_CHANNELS = 10

# How many moves from each end of the trajectory the prompt names individually.
# The middle is elided with its own count, so the prompt states the exact total
# regardless. Five and five keeps a grid scan's trajectory to eleven lines,
# short enough that the warning lines above it stay on screen.
_TRAJECTORY_EDGE_MOVES = 5

# The harness budget to assume when the hook is invoked without `--budget`.
# A render that predates the flag gives this hook the harness default, and a
# pre-flight that outlived it would not degrade the prompt — it would be killed
# mid-render and produce no prompt at all. Five is what such a render allows.
_DEFAULT_HOOK_BUDGET_S = 5.0

# What the pre-flight leaves to the rest of the prompt out of the hook's
# budget. The `GET /queue` snapshot alone is allowed 3 s (`_bridge_get_json`'s
# default) and it is taken before any preview, so a pre-flight that claimed the
# whole budget would be claiming time the snapshot has already spent.
_PROMPT_OVERHEAD_S = 3.0

# The most a pre-flight may ever cost an approver, however generous the
# harness budget is. Past this the prompt is no longer worth waiting for.
_PREVIEW_BUDGET_CEILING_S = 20.0


def _preview_budget(hook_budget_s: float) -> float:
    """The pre-flight budget a hook budget of *hook_budget_s* seconds affords.

    Whichever binds first: the harness budget minus what the rest of the prompt
    needs, or the ceiling an approver is willing to wait. The result can be
    zero or negative — on a render that gives this hook no room for a
    pre-flight, every trajectory degrades to the budget-spent line, which is
    the honest outcome and still a rendered prompt.
    """
    return min(_PREVIEW_BUDGET_CEILING_S, hook_budget_s - _PROMPT_OVERHEAD_S)


def _parse_hook_budget(argv) -> float:
    """The `--budget N` seconds in *argv*, or the default when it is absent.

    The flag is how the render tells this hook what the harness will allow it,
    so that one number sets both the harness timeout and this prompt's
    pre-flight budget. It is optional in both directions: a render that predates
    it passes nothing, and a malformed or non-positive value is a render bug
    that must not cost the approver their prompt — both fall back to the
    harness default rather than raising.
    """
    for index, argument in enumerate(argv):
        raw = None
        if argument == "--budget" and index + 1 < len(argv):
            raw = argv[index + 1]
        elif argument.startswith("--budget="):
            raw = argument.split("=", 1)[1]
        if raw is None:
            continue
        try:
            budget = float(raw)
        except (TypeError, ValueError):
            return _DEFAULT_HOOK_BUDGET_S
        return budget if budget > 0 else _DEFAULT_HOOK_BUDGET_S
    return _DEFAULT_HOOK_BUDGET_S


# Every pre-flight fetch behind ONE prompt, together. Each fetch's timeout is
# what is left of this budget — one item on an enqueue, several on a start —
# so the approver waits at most this long for trajectories, whatever the queue
# holds and however the bridge misbehaves. `main()` re-derives it from
# `--budget`; the value here is what a caller that never parsed an argv list
# gets.
_PREVIEW_BUDGET_S = _PREVIEW_BUDGET_CEILING_S

# How many of a start's pending items get a trajectory. A start drains the
# whole queue, but previewing every item would cost one bridge round trip each;
# the items that run first are the ones an approver can still act on.
_MAX_PREVIEWED_QUEUE_ITEMS = 3

# The roles the pre-flight labels channels with, in capability terms. An
# unrecognised role is rendered with its own word rather than dropped — the
# bridge's reading of the plan's declaration is what this prompt reports.
_ROLE_HEADLINES = {
    "movable": "Channels this launch would move",
    "triggered": "Channels this launch would trigger",
    "readable": "Channels this launch would read",
}


def _fetch_preview(base_url: str, plan_name, plan_args, timeout: float):
    """The pre-flight summary for *plan_name* with *plan_args*, or `None`.

    The parameters go on the wire exactly as the queue item carries them (one
    JSON object), because that is what the route previews. The name is
    percent-encoded: it can be an agent-authored string, and a space or a slash
    in it must land as an unknown plan, never as a malformed request line.
    """
    import urllib.parse

    quoted = urllib.parse.quote(str(plan_name), safe="", errors="replace")
    # Relayed as-is, even if not a dict: a non-object body makes the route
    # answer reason="plan_error" -> rendered "unavailable", which is the
    # honest outcome. Coercing a non-dict to {} here would instead render a
    # trajectory computed with NO parameters as though it were the staged one.
    return _bridge_post_json(base_url, f"/plans/{quoted}/preview", plan_args, timeout)


def _declared_channel_lines(preview) -> list[str]:
    """The channels the launch declares, grouped by role, rendered verbatim.

    The grouping is the bridge's own reading of the plan's role declaration
    against these parameters — this hook does no schema walking and guesses
    nothing from a name. Groups render in whichever order the bridge sent
    them (the route contract puts movable first, then triggered, then
    readable; this function preserves that order rather than establishing it).
    """
    if not isinstance(preview, dict):
        return []

    entries = preview.get("channels")
    entries = entries if isinstance(entries, list) else []

    grouped: dict[str, list[str]] = {}
    for entry in entries:
        if isinstance(entry, dict):
            grouped.setdefault(str(entry.get("role")), []).append(
                _sanitize_label(entry.get("channel"))
            )
    if not grouped:
        return ["Channels: none declared for these parameters."]

    return [
        f"{_ROLE_HEADLINES.get(role, f'Channels declared {_sanitize_label(role)}')}: "
        f"{', '.join(names)}"
        for role, names in grouped.items()
    ]


def _move_line(index: int, move) -> str:
    """One ``N. channel → target`` line, every part escaped to stay on it."""
    if not isinstance(move, dict):
        return f"  {index}. {_sanitize_label(move)}"
    return (
        f"  {index}. {_sanitize_label(move.get('channel'))} → {_sanitize_label(move.get('target'))}"
    )


def _bounded_move_lines(moves: list) -> list[str]:
    """The first and last `_TRAJECTORY_EDGE_MOVES` moves, with the middle counted.

    Numbering is the move's real position in the list the pre-flight returned,
    so the resumed numbering after the elision states how much was skipped a
    second way.
    """
    edge = _TRAJECTORY_EDGE_MOVES
    if len(moves) <= 2 * edge:
        return [_move_line(index, move) for index, move in enumerate(moves, start=1)]

    lines = [_move_line(index, move) for index, move in enumerate(moves[:edge], start=1)]
    hidden = len(moves) - 2 * edge
    noun = "move" if hidden == 1 else "moves"
    lines.append(f"  … {hidden} {noun} not shown …")
    first_tail = len(moves) - edge + 1
    lines.extend(_move_line(first_tail + offset, move) for offset, move in enumerate(moves[-edge:]))
    return lines


def _trajectory_lines(preview) -> list[str]:
    """The setpoint trajectory, or a plain statement that there is none to show.

    Unavailable is a rendering, never a refusal: the prompt still asks, the
    human still decides, and the reason word the pre-flight gave (if it gave
    one) is named so an operator can tell a denied pre-flight from a plan that
    does not build. What this line never does is imply anything about the
    launch itself — an unavailable trajectory is a gap in the evidence, not a
    verdict on the plan.
    """
    if not isinstance(preview, dict):
        return [
            "Setpoint trajectory: unavailable — the pre-flight could not be reached. "
            "Approval is not blocked; this prompt simply cannot show what the launch "
            "would move."
        ]

    if not preview.get("ok"):
        reason = preview.get("reason")
        named = f" (reason: {_sanitize_label(reason)})" if reason else ""
        lines = [
            f"Setpoint trajectory: unavailable{named} — approval is not blocked; this "
            f"prompt cannot show what the launch would move."
        ]
        detail = preview.get("detail")
        if detail:
            lines.append(f"  Pre-flight reported: {_sanitize_label(detail)}")
        return lines

    moves = preview.get("moves")
    moves = moves if isinstance(moves, list) else []
    total = preview.get("total_moves")
    if not total:
        return ["Setpoint trajectory: no moves."]

    if preview.get("truncated"):
        headline = (
            f"Setpoint trajectory — {_sanitize_label(total)} moves in total, of which the "
            f"pre-flight captured the first {len(moves)} (truncated): the last move below "
            f"is NOT the last move of the launch."
        )
    else:
        headline = f"Setpoint trajectory — {_sanitize_label(total)} moves in total:"
    return [headline] + _bounded_move_lines(moves)


_UNKNOWN_HAZARD_LINE = "Hazard: unknown — the pre-flight did not walk this launch."


def _walked_writes(preview):
    """``(writes, total)`` from a walk that completed, else ``None``.

    A count is an ``int`` that is not a ``bool``; anything else is no walk.
    """
    if not isinstance(preview, dict) or not preview.get("ok"):
        return None
    writes = preview.get("writes")
    total = preview.get("total_writes")
    if not isinstance(writes, list) or not isinstance(total, int) or isinstance(total, bool):
        return None
    return writes, total


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _hazard_line(preview) -> str:
    """What this launch writes, as its own walk found it.

    Read from the pre-flight's write total for these parameters, never from
    the plan's declared ``writes`` flag: the walk is the launch's fact. A
    preview that did not walk states that it does not know.
    """
    walked = _walked_writes(preview)
    if walked is None:
        return _UNKNOWN_HAZARD_LINE
    writes, total = walked
    if total == 0:
        return "Hazard: read-only — this launch writes nothing."
    return (
        f"Hazard: this launch writes {_plural(total, 'value')} "
        f"to {_plural(len(writes), 'channel')}."
    )


def _write_entry_line(entry) -> str:
    """One ``ADDRESS — C writes of VALUE`` line, every part escaped to stay on it."""
    if not isinstance(entry, dict):
        return f"  {_sanitize_label(entry)}"
    channel = _sanitize_label(entry.get("channel"))
    device = entry.get("device")
    named = (
        f" (device {_sanitize_label(device)})"
        if device is not None and device != entry.get("channel")
        else ""
    )
    count = entry.get("count")
    counted = (
        _plural(count, "write")
        if isinstance(count, int) and not isinstance(count, bool)
        else f"{_sanitize_label(count)} writes"
    )
    value = entry.get("value")
    stated = ", values vary" if value is None else f" of {_sanitize_label(value)}"
    return f"  {channel}{named} — {counted}{stated}"


def _writes_lines(preview) -> list[str]:
    """Every channel the launch writes, with its count and value; nothing if none.

    Bounded at ``_WRITES_LISTED_CHANNELS`` lines; the channels past it are
    counted with their writes on one line.
    """
    walked = _walked_writes(preview)
    if walked is None or walked[1] == 0:
        return []
    writes = walked[0]
    lines = ["Writes, per channel:"]
    lines.extend(_write_entry_line(entry) for entry in writes[:_WRITES_LISTED_CHANNELS])
    hidden = writes[_WRITES_LISTED_CHANNELS:]
    if hidden:
        hidden_writes = 0
        for entry in hidden:
            count = entry.get("count") if isinstance(entry, dict) else None
            if isinstance(count, int) and not isinstance(count, bool):
                hidden_writes += count
        lines.append(
            f"  … {len(hidden)} more {'channel' if len(hidden) == 1 else 'channels'}, "
            f"{_plural(hidden_writes, 'write')}, not shown …"
        )
    return lines


def _stop_writes_lines(preview) -> list[str]:
    """What the run may write if it stops a positioner mid-move; nothing if none.

    Read from the same walk as the writes list and kept apart from it: these
    writes are made only if the run stops while a move is unfinished.
    """
    walked = _walked_writes(preview)
    stops = preview.get("stop_writes") if walked is not None else None
    if not isinstance(stops, list) or not stops:
        return []
    lines = ["May be written if the run stops mid-move:"]
    for entry in stops[:_WRITES_LISTED_CHANNELS]:
        if not isinstance(entry, dict):
            lines.append(f"  {_sanitize_label(entry)}")
            continue
        channel = _sanitize_label(entry.get("channel"))
        device = entry.get("device")
        named = (
            f" (device {_sanitize_label(device)})"
            if device is not None and device != entry.get("channel")
            else ""
        )
        lines.append(f"  {channel}{named} — {_sanitize_label(entry.get('value'))}")
    hidden = len(stops) - _WRITES_LISTED_CHANNELS
    if hidden > 0:
        lines.append(f"  … {hidden} more {'channel' if hidden == 1 else 'channels'}, not shown …")
    return lines


def _preview_lines(preview) -> list[str]:
    """The whole pre-flight block: hazard, declared channels, writes, stops, trajectory."""
    return (
        [_hazard_line(preview)]
        + _declared_channel_lines(preview)
        + _writes_lines(preview)
        + _stop_writes_lines(preview)
        + _trajectory_lines(preview)
    )


def _describe_plan_provenance(base_url: str, plan_name: str) -> list[str]:
    """Render a plan's provenance/trust tier, validation, and source.

    This is the human backstop for the plan-validator's documented, accepted
    residual (a `getattr`/string-concat obfuscated body that passes the
    sandbox's AST import/pattern scan — see `plan_validation.py`'s module
    docstring): an approver who can actually SEE the plan's source has a
    chance to refuse it even where the earlier automated stages could not.
    Every bridge call goes through `_bridge_get_json`, so any fetch/parse
    failure just yields a shorter line list — never an exception.
    """
    lines: list[str] = []

    plans = _bridge_get_json(base_url, "/plans") or []
    plan_entry = next(
        (p for p in plans if isinstance(p, dict) and p.get("name") == plan_name), None
    )

    source_info = _bridge_get_json(base_url, f"/plans/{plan_name}/source")
    provenance = (source_info or {}).get("provenance") or (plan_entry or {}).get("provenance")
    if provenance in ("session", "unreviewed"):
        lines.append(f"Provenance: {provenance.upper()} — AGENT-AUTHORED, NOT REVIEWED BY A HUMAN")
    elif provenance:
        lines.append(f"Provenance: {_sanitize_label(provenance)} (operator-supplied)")
    else:
        lines.append("Provenance: unknown")

    if source_info is None:
        lines.append("Validation status: unknown (could not reach the plan-source endpoint)")
    elif provenance in ("session", "unreviewed"):
        lines.append(
            "Validation status: PASSED (content hash matches a recorded validation run)"
            if source_info.get("validated")
            else "Validation status: NO PASSING RECORD — would be refused at enqueue"
        )
    else:
        lines.append("Validation status: not applicable (operator-supplied plan)")

    if source_info is not None:
        source_text = source_info.get("source", "")
        if source_text:
            note = " (truncated)" if source_info.get("truncated") else ""
            lines.append(f"\nPlan source{note}:\n{escape_backslashes(str(source_text))}")

    return lines


# How many queued items a start-approval prompt names individually before it
# summarises the rest. A start drains the WHOLE queue, so the approver needs
# the list; an unbounded list would let a large queue push the warning lines
# off the top of the prompt.
_MAX_LISTED_QUEUE_ITEMS = 10

# The manager's one quiescent state. Deliberately a single token tested
# NEGATIVELY (see `_queue_activity_lines`): everything that is not this word —
# including a state this hook has never heard of, and a missing value — counts
# as "the queue may be under way" and earns a warning. The inverse spelling (a
# replica of the manager's active-state list) would fail OPEN on any state
# added upstream, which is the wrong direction for a line that tells a human
# whether approving an enqueue is approving an execution.
_IDLE_MANAGER_STATE = "idle"


def _queue_snapshot(base_url: str):
    """`GET /queue`, or `None` on any failure. Fail-open like every fetch here."""
    snapshot = _bridge_get_json(base_url, "/queue")
    return snapshot if isinstance(snapshot, dict) else None


def _queue_activity_lines(snapshot) -> list[str]:
    """State whether the queue is already draining toward hardware.

    This is the fact the tool call itself cannot show. Adding to an idle queue
    stages work for a later, separately-approved start; adding to a draining
    one hands the item to the RunEngine with no further human action, and the
    approval prompt is the only place a human can tell those apart.

    Three tiers, most specific first. The two precise headlines are classified
    from what was OBSERVED — a running item, or autostart reported on. The
    third is a single-token NEGATIVE test, ``manager_state != "idle"``, which
    catches every other way the queue can be under way (``starting_queue`` most
    importantly: a start is already in flight but no item is running yet, so
    the observed tests alone would have shown the calm headline on the one line
    whose whole job is telling a human that an enqueue is really an execution).

    Testing for the ONE idle token rather than replicating the manager's set of
    six active states is the difference between failing closed and failing
    open: if the manager ever renames or adds an active state, an unknown token
    is simply "not idle" and still warns, whereas a stale copy of the active
    list would silently classify it as safe. This hook runs standalone, in a
    different process/venv, and cannot import OSPREY, so that direction matters.
    A missing ``manager_state`` counts as not-idle for the same reason — the
    calm sentence must never render around an unknown state.

    The raw ``manager_state`` is printed in every tier so the approver sees the
    manager's own word for it either way.
    """
    if snapshot is None:
        return ["Queue state: unavailable (the bridge could not be reached)."]

    status = snapshot.get("status")
    status = status if isinstance(status, dict) else {}
    raw_state = status.get("manager_state")
    state = _sanitize_label(raw_state)
    pending = status.get("items_in_queue")
    running = snapshot.get("running_item")

    if isinstance(running, dict) and running:
        headline = (
            f"⚠  A PLAN IS ALREADY RUNNING (manager state: {state}) — the queue is "
            f"draining, so an item added now executes with no further approval."
        )
    elif status.get("queue_autostart_enabled"):
        headline = (
            f"⚠  THE QUEUE IS STARTED (autostart on, manager state: {state}) — an item "
            f"added now runs as soon as the queue reaches it, with no further approval."
        )
    elif raw_state != _IDLE_MANAGER_STATE:
        headline = (
            f"⚠  THE QUEUE IS NOT IDLE (manager state: {state}) — it may already be "
            f"draining; an item added now may execute with no further approval."
        )
    else:
        headline = f"No plan is currently running (manager state: {state})."

    lines = [headline]
    if pending is not None:
        lines.append(f"Items already queued: {_sanitize_label(pending)}")
    if status.get("queue_stop_pending"):
        lines.append("A stop is PENDING: the queue halts after the running item finishes.")
    return lines


#: What an approver is told in place of a trajectory the shared budget could
#: not fund. One sentence for every way the deadline can cut a preview —
#: skipped before the fetch, or cut off during it — because the two are the
#: same fact to the person deciding: this prompt ran out of time, and that is
#: not a reason to withhold approval.
_BUDGET_SPENT_TRAJECTORY_LINE = (
    "Setpoint trajectory: unavailable — the pre-flight budget for this "
    "prompt is spent. Approval is not blocked."
)


def _preview_deadline() -> float:
    """This prompt's pre-flight budget as a `time.monotonic` instant.

    Every pre-flight behind one prompt shares it, so an approver waits at most
    the budget once, whatever the prompt previews. Measured from hook entry
    rather than from the first fetch, because that is where the harness's own
    clock starts: the config read and the `GET /queue` snapshot are already
    gone from it by the time anything is previewed.
    """
    return _HOOK_ENTERED_AT + _PREVIEW_BUDGET_S


def _budgeted_preview_lines(base_url: str, plan_name, plan_args, deadline: float) -> list[str]:
    """One pre-flight's lines, fetched with whatever is left of *deadline*.

    The fetch's ceiling is the remaining budget rather than a constant of its
    own, so no preview can outlive the process the harness will kill — and
    several previews behind one prompt cost the approver one bounded wait
    between them all rather than one wait each.

    What a slow bridge yields therefore depends on which budget binds. With
    more than the bridge's own budget left (~10 s of polling plus at most one
    in-flight RPC) the bridge answers first and the approver reads its
    refusal, `function_timeout`, which is not retryable; with less, this
    client gives up first and the budget-spent line says so. A preview the
    deadline cut — skipped because nothing was left, or cut off mid-fetch —
    renders that line either way. A
    preview that failed for any other reason (an unreachable bridge, a
    refusal) keeps its own reason word: those name something the approver can
    act on, where a spent budget names only this prompt's own impatience.
    """
    return _budgeted_preview(base_url, plan_name, plan_args, deadline)[1]


def _budgeted_preview(
    base_url: str, plan_name, plan_args, deadline: float
) -> tuple[Any, list[str]]:
    """``(preview, lines)``: one pre-flight fetched within *deadline*, and its lines.

    ``preview`` is the bridge's answer, or ``None`` when none arrived; the
    lines are what :func:`_budgeted_preview_lines` renders for it.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, [_UNKNOWN_HAZARD_LINE, _BUDGET_SPENT_TRAJECTORY_LINE]
    preview = _fetch_preview(base_url, plan_name, plan_args, remaining)
    if preview is None and time.monotonic() >= deadline:
        return None, [_UNKNOWN_HAZARD_LINE, _BUDGET_SPENT_TRAJECTORY_LINE]
    return preview, _preview_lines(preview)


def _resolved_plan_args(preview, staged):
    """The argument set to print and whether it is the pre-flight's resolved set.

    The pre-flight resolves the staged arguments the way the enqueue does, so
    its ``plan_args`` is the set the queued item will carry, defaults
    included: that set comes back with the flag ``True``. When it resolved
    none (the arguments are not a valid set, or no pre-flight answered) the
    pair is *staged*, the draft as typed, with the flag ``False``.
    """
    resolved = preview.get("plan_args") if isinstance(preview, dict) else None
    if isinstance(resolved, dict):
        return resolved, True
    return staged, False


def _item_trajectory_lines(base_url: str, item: dict, deadline: float) -> list[str]:
    """One pending item's pre-flight block, indented under its own line.

    The indent is all this adds: a start's items are a numbered list, and a
    trajectory belongs to the item above it rather than to the prompt.
    """
    return [
        f"    {line}"
        for line in _budgeted_preview_lines(
            base_url, item.get("name"), item.get("kwargs"), deadline
        )
    ]


def _queue_item_lines(snapshot, base_url: str) -> list[str]:
    """Name what a start would actually run, and flag anything agent-authored in it.

    A start drains every pending item, not only the one the agent just added,
    so the approver has to see the whole list. Session/unreviewed plans are
    called out as a group from a single `GET /plans` — per-plan source fetches
    would multiply the prompt's bridge calls by the queue length.

    The items that run first also carry their pre-flight trajectory, capped at
    `_MAX_PREVIEWED_QUEUE_ITEMS` and sharing one time budget (see
    :func:`_preview_deadline`): the trajectories an approver can still act on,
    without making the prompt's cost grow with the queue.
    """
    items = snapshot.get("items") if snapshot else None
    items = [item for item in (items or []) if isinstance(item, dict)]
    running = snapshot.get("running_item") if snapshot else None

    lines: list[str] = []
    if isinstance(running, dict) and running:
        lines.append(f"Currently running: {_sanitize_label(running.get('name'))}")

    if not items:
        lines.append("Pending items: none — starting an empty queue runs nothing.")
        return lines

    lines.append(f"Pending items ({len(items)}), in execution order:")
    deadline = _preview_deadline()
    for index, item in enumerate(items[:_MAX_LISTED_QUEUE_ITEMS], start=1):
        rendered = f"  {index}. {_sanitize_label(item.get('name'))}"
        kwargs = item.get("kwargs")
        if kwargs:
            rendered += f" {json.dumps(kwargs)}"
        lines.append(rendered)
        if index <= _MAX_PREVIEWED_QUEUE_ITEMS:
            lines.extend(_item_trajectory_lines(base_url, item, deadline))
    if len(items) > _MAX_PREVIEWED_QUEUE_ITEMS:
        lines.append(
            f"  Trajectories above cover the first {_MAX_PREVIEWED_QUEUE_ITEMS} items only; "
            f"the rest run without one shown here."
        )
    if len(items) > _MAX_LISTED_QUEUE_ITEMS:
        lines.append(f"  … and {len(items) - _MAX_LISTED_QUEUE_ITEMS} more.")

    plans = _bridge_get_json(base_url, "/plans") or []
    untrusted = {
        plan["name"]
        for plan in plans
        if isinstance(plan, dict)
        and isinstance(plan.get("name"), str)
        and plan.get("provenance") in ("session", "unreviewed")
    }
    queued_untrusted = sorted({item.get("name") for item in items if item.get("name") in untrusted})
    if queued_untrusted:
        names = ", ".join(_sanitize_label(name) for name in queued_untrusted)
        lines.append(f"⚠  AGENT-AUTHORED, NOT REVIEWED BY A HUMAN — this start would run: {names}")
    return lines


# ---------------------------------------------------------------------------
# Plan lanes: WHICH Bluesky stack a queue operation would act on
# ---------------------------------------------------------------------------
# A plan lane is a whole Bluesky stack — bridge, queue manager, worker — wired
# at RENDER time to one control-system target. Nearly every deployment renders
# one; a deployment that opted into `bluesky.second_lane` renders two, one per
# target, and then "start the queue" is an ambiguous instruction about hardware
# motion until a lane is named.
#
# Two sources, and the split matters:
#
# * the lane MAP (which lanes exist, and which target each serves) is
#   render-time truth and comes from the rendered config's `services.<lane>`
#   blocks — the deployment's own statement of its shape, and the same key the
#   host reads (`mcp_server/bluesky/lanes.discover_lanes`). Session state could
#   not answer it: a lane's target does not move when a session switches;
# * the control target still comes exclusively from the record, exactly as
#   the `Target:` line does. Reading it from config would produce a confident,
#   stale answer on the one deployment shape this axis exists for.
#
# The active lane is the lane whose target equals the recorded control target —
# the same exact-match-on-exactly-one rule the host applies, so this prompt and
# the tool that later refuses agree about which lane is addressed. Zero matches and two
# matches are both "no answer", and no answer is rendered as an explicit
# unresolved line rather than as a guess.

#: The lane every deployment has had since the plan stack shipped.
_LANE_ONE = "bluesky"

#: Every service key that can name a lane, in render order. Literals for the
#: same reason the describer tables' keys are: this hook is deployed standalone
#: and cannot import `osprey.bluesky_bridge_connection.LANE_KEYS`.
_LANE_KEYS = ("bluesky", "bluesky_va", "bluesky_live", "bluesky_standin")


#: The two control-system types whose deployments run a machine they stand up
#: themselves, and the three target names a lane can be wired to. Literals for
#: the same reason the lane keys are: this hook is deployed standalone and can
#: import neither ``osprey_connectors.types`` nor ``target_state``'s
#: ``TARGET_VA``/``TARGET_LIVE``/``TARGET_STANDIN``.
_VIRTUAL_ACCELERATOR_TYPE = "virtual_accelerator"
_STANDIN_TYPE = "standin"
_TARGET_VA = "va"
_TARGET_LIVE = "live"
_TARGET_STANDIN = "standin"

#: The target each self-standing machine's type is the baseline of. A type
#: absent from this table describes the facility's own machine, hence ``live``.
_DEFAULT_TARGETS = {
    _VIRTUAL_ACCELERATOR_TYPE: _TARGET_VA,
    _STANDIN_TYPE: _TARGET_STANDIN,
}


def _default_target(config: dict) -> str:
    """The target this deployment's config declares as its baseline.

    The stdlib restatement of ``target_banner.resolve_default_target``, and the
    fallback a lane with no declared ``target`` takes — the same substitution
    ``lanes.discover_lanes`` makes host-side and ``queue_backend`` makes
    bridge-side, so all three answer "which target does this lane serve"
    identically. Without it a hand-degraded config (a lane block whose ``target``
    key was dropped) would render "no lane serves your target" over a deployment
    whose lanes cover it perfectly.

    ``va`` for a virtual accelerator, ``standin`` for the stand-in, and
    ``live`` for everything else. A stand-in deployment answering ``live`` here
    would name its lanes for the facility's own machine, which is the one
    direction a wrong answer must never go.

    This is lane TOPOLOGY, not identity: it answers what the deployment is wired
    to, which is a render-time fact config is the authority on. Where the
    DEPLOYMENT is pointed is a different question, and only the record may
    answer it.
    """
    section = config.get("control_system") if isinstance(config, dict) else None
    cs_type = section.get("type") if isinstance(section, dict) else None
    if not isinstance(cs_type, str):
        return _TARGET_LIVE
    return _DEFAULT_TARGETS.get(cs_type, _TARGET_LIVE)


def _lane_block(config: dict, lane_key: str) -> dict:
    """A lane's ``services.<lane>`` block, or ``{}`` if it has none."""
    services = config.get("services") if isinstance(config, dict) else None
    block = services.get(lane_key) if isinstance(services, dict) else None
    return block if isinstance(block, dict) else {}


def _rendered_lanes(config: dict) -> list[tuple[str, str]]:
    """``[(lane key, the target it serves)]`` in render order.

    A lane exists in the rendered config as its own ``services.<lane>`` block,
    and carries a ``target`` key only on a two-lane deploy — the single-lane
    block has never needed one, which is what keeps a single-lane prompt
    byte-for-byte what it always was. A lane without one therefore serves the
    deployment BASELINE (:func:`_default_target`), which is the substitution
    both the host and the bridge make for the same block.

    Lane 1 is reported whether or not the config names it, because a config this
    hook could not read must not be able to make the default lane disappear.
    """
    baseline = _default_target(config)
    lanes = [
        (key, _declared_lane_target(config, key) or baseline)
        for key in _LANE_KEYS
        if _lane_block(config, key)
    ]
    if not any(key == _LANE_ONE for key, _ in lanes):
        lanes.insert(0, (_LANE_ONE, baseline))
    return lanes


def _declared_lane_target(config: dict, lane_key: str) -> str | None:
    """The control target a lane's own config block declares, or ``None``.

    Read exactly as ``bluesky_bridge_connection.lane_declared_target`` reads it,
    whitespace included: the tool this prompt gates resolves the same key
    through that function, and a value one of them trims and the other does not
    is a lane the two answer for differently.
    """
    target = _lane_block(config, lane_key).get("target")
    return target if isinstance(target, str) and target else None


class _LaneSituation(TypedDict):
    """The resolved record the lane lines are rendered from."""

    lanes: list[tuple[str, str]]
    multi: bool
    record: dict | None
    control_target: str | None
    active: str | None
    hook_input: dict | None


def _lane_situation(config: dict, hook_input=None, read_record=None) -> _LaneSituation:
    """Everything the lane lines are rendered from, resolved once.

    Keys: ``lanes`` (the rendered map), ``multi`` (whether there is anything to
    address at all), ``record`` (the deployment's control context, or ``None``),
    ``control_target`` and ``active`` (the lane serving it, or ``None``), and
    ``hook_input`` (the payload the machine kinds are resolved from).

    Never raises: an unreadable config is a single-lane deployment and an
    unreadable record is an unknown control target, which are the two
    answers that degrade the prompt rather than blocking it.

    The record is read only when there is more than one lane. A single-lane
    deployment has nothing to address, renders no lane line at all, and must
    therefore do exactly the work — and exactly the file reads — it did before
    lanes existed. That is why *read_record* is a reader and not a record: the
    prompt's one read happens here when a lane has to be resolved, and does not
    happen at all when none does.
    """
    try:
        lanes = _rendered_lanes(config)
    except Exception:
        # Unreachable in practice (`_rendered_lanes` reads only mappings), and a
        # single-lane answer either way — no lane line is rendered from it. The
        # target named is the loud one, so a bug here cannot quietly say
        # "simulation".
        lanes = [(_LANE_ONE, _TARGET_LIVE)]
    record = (read_record or _record_reader(hook_input))() if len(lanes) > 1 else None
    control_target = None
    if _target_state is not None and record is not None:
        try:
            control_target = _target_state.selected_target(record)
        except Exception:
            control_target = None
    matches = [key for key, target in lanes if control_target and target == control_target]
    return {
        "lanes": lanes,
        "multi": len(lanes) > 1,
        "record": record,
        "control_target": control_target,
        "active": matches[0] if len(matches) == 1 else None,
        "hook_input": hook_input,
    }


def _lane_target_of(situation: _LaneSituation, lane_key: str | None) -> str | None:
    """The target the named lane serves, per the rendered config."""
    for key, target in situation["lanes"]:
        if key == lane_key:
            return target
    return None


def _lane_target_phrase(situation: _LaneSituation, lane_target) -> str:
    """How a lane's target is spoken of, with an explicit word for every gap.

    The identity voice is :func:`_target_identity_phrase`'s, so a lane and the
    ``Target:`` line above it name one machine the same way. What this adds is
    the way a lane can have no phrasable identity — no live controls server
    publishing anything about the target the lane serves — said out loud rather
    than left blank or guessed at.

    The empty-target guard is defensive only: every lane :func:`_rendered_lanes`
    reports serves a target, declared or baseline. It is here so that a caller
    naming a lane this deployment does not render gets a word rather than the
    string ``None``.
    """
    if not lane_target:
        return "target unknown to this prompt"
    phrase = _target_identity_phrase(situation["record"], lane_target, situation.get("hook_input"))
    if phrase:
        return phrase
    return f"{_sanitize_label(lane_target)} (identity not published by any live server)"


def _lane_roster_text(situation: _LaneSituation) -> str:
    """Every rendered lane and the target it serves, for a refusal line."""
    return ", ".join(
        f"{_prompt_text(key)} ({_sanitize_label(target)})" for key, target in situation["lanes"]
    )


def _control_target_phrase(situation: _LaneSituation) -> str:
    """How the deployment's own target is spoken of in a lane line."""
    control_target = situation["control_target"]
    if not control_target:
        return "unavailable (the control target could not be read)"
    return _lane_target_phrase(situation, control_target)


def _unresolved_lane_lines(situation: _LaneSituation, action: str) -> list[str]:
    """Why no lane could be named, in the operator's terms. Never empty.

    Both branches state the consequence — this deployment refuses an unaddressed
    plan operation rather than picking a machine — because an approver reading a
    lane line has to know whether approving would achieve anything.
    """
    if not situation["control_target"]:
        return [
            f"Bluesky PLAN lane: unresolved — the control target could not be "
            f"read, so this prompt cannot name the lane {action} would act on. Approval "
            f"is not blocked; this deployment renders {len(situation['lanes'])} lanes "
            f"({_lane_roster_text(situation)})."
        ]
    return [
        f"⚠  NO ACTIVE BLUESKY PLAN LANE — this login is on the "
        f"{_sanitize_label(situation['control_target'])} target, which no single rendered lane "
        f"serves (rendered lanes: {_lane_roster_text(situation)}). {action} will be "
        f"REFUSED."
    ]


def _lane_bridge_url(lane_key, config: dict) -> str | None:
    """The base URL of one lane's bridge, or ``None`` when it cannot be resolved.

    Lane 1 resolves exactly as it always has (:func:`_resolve_bridge_url`), so a
    single-lane deployment makes the same call to the same place. A second lane
    has no ``bluesky.bridge_url`` of its own: its address is the loopback URL of
    the port the build published for it, which is the same derivation
    ``bluesky_bridge_connection.resolve_bridge_url`` applies, plus the per-lane
    ``<LANE>_BRIDGE_URL`` override the framework sets per bridge instance.

    ``None`` rather than lane 1's URL when a second lane's port is missing: a
    queue listing fetched from the WRONG lane would describe a different machine
    than the one being approved, which is worse than no listing at all. The
    caller renders :func:`_unaddressable_lane_line` for it, which says a
    different thing from "the bridge could not be reached" — one is a config
    that never published an address, the other an address nobody answered.
    """
    if not lane_key or lane_key == _LANE_ONE:
        # ``or None``: :func:`_resolve_bridge_url` returns "" when it can derive
        # no address at all, and this function's contract is None for that. An
        # empty string would slip past every caller's ``is None`` branch and be
        # dialed as a relative URL instead of rendering the unaddressable-lane
        # line — the same "config published no address" case a second lane hits
        # two lines below.
        return _resolve_bridge_url(config) or None
    full = os.environ.get(f"{lane_key.upper()}_BRIDGE_URL")
    if full:
        return full.rstrip("/")
    port = _lane_block(config, lane_key).get("port")
    return f"http://127.0.0.1:{port}" if port else None


def _unaddressable_lane_line(lane_key) -> str:
    """One line for a lane this deployment publishes no address for.

    Deliberately distinct from the "could not be reached" line: an operator who
    reads "unavailable" reaches for the bridge's logs, and this case has no
    bridge to look at — the rendered config simply carries no port for the lane,
    so nothing was ever asked.
    """
    return (
        f"Queue state: unavailable — this deployment's config publishes no port for the "
        f"{_prompt_text(lane_key)} lane, so its bridge cannot be reached from here. Approval is not "
        f"blocked."
    )


def _describe_queue_add(
    tool_input: dict, config: dict, hook_input=None, read_record=None
) -> list[str]:
    """Render the enqueue-approval prompt's draft/plan/queue detail lines.

    `queue_add` carries only a pinned `draft_revision` (no run record exists
    yet — the bridge mints the run *from* the draft at enqueue). So this
    fetches the shared plan draft (`GET /draft`) and renders exactly what would
    be queued: the plan name, the complete argument set the pre-flight
    resolved from the staged args (the line is labelled 'Plan args' for the
    resolved set and 'Plan args (as typed)' for the staged set), whether the draft still
    matches the pinned revision, the hazard line (what this launch's own walk
    writes), the declared channels, the writes list per channel and the
    setpoint trajectory the launch would actually drive (see
    :func:`_preview_lines`), the plan's
    provenance/validation/source (see :func:`_describe_plan_provenance`), and
    whether the queue is already draining — which is what decides whether
    approving this enqueue is approving an execution.

    Fail-open is guaranteed three ways: every bridge call goes through
    `_bridge_get_json` (any fetch/parse failure → `None`), a valid-but-misshaped
    `GET /draft` body is caught by the `isinstance` guard here (→ queue lines
    only), and `main` wraps the whole call in a final try/except. The
    approval prompt must always render, degraded if need be, never blocked.

    On a deployment with two plan lanes the first line names the lane the item
    would BIND to — the active one, the lane serving the recorded control target — and
    everything below it is fetched from THAT lane's bridge: each lane holds its
    own draft and its own queue, so lane 1's answers would describe a different
    machine than the one being approved. A single-lane deployment has no lane to
    choose and renders exactly what it always did.
    """
    situation = _lane_situation(config, hook_input, read_record)
    lines: list[str] = []
    lane_key = None
    if situation["multi"]:
        lane_key = situation["active"]
        if lane_key is None:
            return _unresolved_lane_lines(situation, "Queuing a Bluesky PLAN") + [
                "The staged draft and the queue are NOT previewed below: this prompt "
                "cannot tell which lane's queue the item would land in, and previewing "
                "the wrong lane would describe a different machine."
            ]
        lines.append(
            f"Bluesky PLAN lane: {lane_key} "
            f"(target: {_lane_target_phrase(situation, _lane_target_of(situation, lane_key))}) "
            f"— the lane serving this login's target, which is where this plan binds."
        )

    base_url = _lane_bridge_url(lane_key, config)
    if base_url is None:
        lines.append(_unaddressable_lane_line(lane_key))
        return lines
    lines.extend(_queue_activity_lines(_queue_snapshot(base_url)))

    snapshot = _bridge_get_json(base_url, "/draft")
    if not isinstance(snapshot, dict):
        # Bridge unreachable, a malformed body, or an unexpected shape — fail
        # open with no draft detail; the queue lines and plain reason remain.
        return lines

    pinned = tool_input.get("draft_revision")
    current_revision = snapshot.get("revision")
    draft = snapshot.get("draft")

    lines.append(_revision_match_line(pinned, current_revision))

    if not isinstance(draft, dict) or not draft.get("plan_name"):
        lines.append(
            "Draft: EMPTY — no plan is staged in the shared draft; there is "
            "nothing to queue (the bridge would refuse this enqueue)."
        )
        return lines

    plan_name = draft["plan_name"]
    lines.append(f"Plan: {_sanitize_label(plan_name)}")

    staged = draft.get("plan_args")
    preview, preview_lines = _budgeted_preview(base_url, plan_name, staged, _preview_deadline())
    plan_args, resolved = _resolved_plan_args(preview, staged)
    if plan_args:
        label = "Plan args" if resolved else "Plan args (as typed)"
        lines.append(f"{label}: {json.dumps(plan_args)}")

    # Before the source block: the trajectory is the answer to "what would this
    # move", and burying it under a plan body the approver has to scroll past
    # is the same as not showing it.
    lines.extend(preview_lines)
    lines.extend(_describe_plan_provenance(base_url, plan_name))
    return lines


def _lane_start_lines(situation: _LaneSituation, tool_input: dict) -> tuple[list[str], str | None]:
    """The lane block for a start, and the lane whose queue to preview.

    Returns ``([], None)`` on a single-lane deployment — nothing to address, and
    the queue listing comes from the one bridge it always came from.

    On a two-lane deployment the start is an ADDRESS, and this renders whether
    the address is one the deployment will honour. The mismatch case is the
    reason the block exists: a session that switched targets between the enqueue
    and the start would otherwise be shown a queue listing with no hint that
    starting it drives the machine the session has just left. The host refuses
    such a start (``lane_mismatch``), so the prompt says so rather than asking a
    human to approve something that cannot happen.

    The second element is the lane whose queue the prompt should show: the bound
    one when it is real, and ``None`` when no lane can be named — in which case
    a listing would be a listing of the wrong queue.
    """
    if not situation["multi"]:
        return [], None

    requested = tool_input.get("lane")
    requested = requested.strip() if isinstance(requested, str) and requested.strip() else None
    active = situation["active"]

    if requested is None:
        lines = [
            f"⚠  NO LANE NAMED — this deployment renders {len(situation['lanes'])} Bluesky "
            f"PLAN lanes ({_lane_roster_text(situation)}), so a start has to name which "
            f"one (lane=<the lane id queue_add returned>). Starting will be REFUSED."
        ]
        if active:
            lines.append(
                f"The lane serving this login's target is {_prompt_text(active)} "
                f"(target: {_lane_target_phrase(situation, _lane_target_of(situation, active))})."
            )
        return lines, None

    shown = _sanitize_label(requested)
    if all(key != requested for key, _ in situation["lanes"]):
        return [
            f"⚠  UNKNOWN LANE — this deployment renders no {_prompt_text(requested)} Bluesky "
            f"PLAN lane (rendered lanes: {_lane_roster_text(situation)}). Starting will be REFUSED."
        ], None

    bound_phrase = _lane_target_phrase(situation, _lane_target_of(situation, requested))
    bound_line = f"Bluesky PLAN lane: {shown} (target: {bound_phrase})"

    if active == requested:
        return [f"{bound_line} — the lane serving this login's target."], requested

    if situation["control_target"] is None:
        # The lane is real and the queue below is genuinely its own; what cannot
        # be said is whether it is the lane this login is on. Saying "mismatch"
        # here would be a claim the record never made.
        return [
            bound_line,
            "The control target could not be read, so this prompt cannot say "
            "whether that is the lane this login is on. Approval is not blocked; a "
            "start on a lane the deployment has left is refused by the deployment.",
        ], requested

    lines = [
        f"⚠  LANE MISMATCH — the {_prompt_text(requested)} lane serves {bound_phrase}; this login "
        f"is on the {_control_target_phrase(situation)} target. Starting will be REFUSED."
    ]
    if active:
        lines.append(
            f"The lane serving this login's target is {_prompt_text(active)} — start that one "
            f"instead, but only if its queue is what should run."
        )
    else:
        lines.append(
            f"No single rendered lane serves this login's target "
            f"(rendered lanes: {_lane_roster_text(situation)})."
        )
    # Last, directly above the listing it owns: the warning leads, and the label
    # under it is what tells the approver whose queue the items below are.
    lines.append(f"{bound_line} — the queue listed below is this lane's.")
    return lines, requested


#: Queue-start stamps live beside the write-approval stamps, under their own
#: prefix. They bind a different thing — which queue was listed, not which
#: target was named — and are read by a different tool, so neither kind's prune
#: may sweep the other's files and neither kind's writer may rewrite them.
QUEUE_START_APPROVAL_PREFIX = "queue_start_approval_"


def _stamped_lane(lane) -> str:
    """The lane id a start stamp is written under: lane 1 when none is named.

    A single-lane deployment addresses nothing — its start carries no lane and
    the tool starts the only lane there is — so both sides spell that case the
    same way rather than inventing a second name for it.
    """
    return lane.strip() if isinstance(lane, str) and lane.strip() else _LANE_ONE


def queue_start_approval_filename(session, lane) -> str:
    """The file a start prompt rendered for *lane* under *session* is stamped in.

    One file per (session, lane). A start is addressed to a lane, and two lanes
    can be prompted in the SAME turn: Claude Code runs the hook for every tool
    call of a parallel block before any of those tools run, so one file per
    session would let the second prompt overwrite the first lane's token — and
    that lane's start would then quote a token from a queue nobody showed its
    approver.

    The session component is the write stamps' slug, so the queue tool restates
    one derivation rather than two. Lane ids come from the rendered config's own
    vocabulary and are already file-name safe; the substitution is there so a
    config that smuggles in something else names a strange file in this
    directory instead of a file outside it.
    """
    slug = write_approval_session_slug(session)
    lane_component = re.sub(r"[^A-Za-z0-9_.-]", "-", _stamped_lane(lane))
    return f"{QUEUE_START_APPROVAL_PREFIX}{slug}_{lane_component}{WRITE_APPROVAL_SUFFIX}"


def _plan_queue_uid(snapshot):
    """The queue's own token as ``GET /queue`` reports it, or ``None``.

    ``None`` for anything that is not a non-empty string — an older bridge that
    reports no token, a malformed payload — and a stamp carrying ``None`` is one
    the tool sends no token for. An unbound start is refused by nothing, which
    is how every deployment behaved before this existed; a token invented here
    would be refused by everything.
    """
    status = snapshot.get("status") if isinstance(snapshot, dict) else None
    uid = status.get("plan_queue_uid") if isinstance(status, dict) else None
    return uid if isinstance(uid, str) and uid else None


def _stamp_queue_start(hook_input, lane, snapshot) -> None:
    """Record the queue a start prompt listed, for the tool that will start it.

    A start carries at most a lane id, so what a human approves is the queue
    they were SHOWN — and any add, move or remove landing between the click and
    the tool call replaces it. ``GET /queue`` answers the listing and the
    queue's token in one read, so the token stamped here is the token OF the
    list rendered above it: the tool quotes it back as
    ``expected_plan_queue_uid`` and the bridge refuses a start whose queue has
    moved since.

    A session-less render stamps nothing. The write stamps' ``anon`` collision
    is benign because that file's name is the write's own hash — every process
    landing on it stamped the same write. A queue token is not: two
    unattributed processes looking at two different queues would hand each
    other bindings, and a start bound to a queue its approver never saw is the
    one outcome this mechanism exists to prevent.

    Never raises and never blocks the prompt: a stamp that cannot be written is
    a start that sends no token, exactly as a deployment rendered before this
    existed behaves.
    """
    try:
        if _target_state is None:
            return
        session = _target_state.session_key()
        if not session:
            return
        directory = _target_state.resolve_state_dir(hook_input)
        if not directory:
            return
        os.makedirs(directory, exist_ok=True)
        _prune_approval_stamps(directory, QUEUE_START_APPROVAL_PREFIX)
        _write_stamp(
            os.path.join(directory, queue_start_approval_filename(session, lane)),
            {
                "lane": _stamped_lane(lane),
                "plan_queue_uid": _plan_queue_uid(snapshot),
                "ts": time.time(),
            },
        )
    except Exception:
        return


def _null_queue_start_stamps(hook_input) -> None:
    """Withdraw every queue token this session has stamped. Never raises.

    Called from each return that showed no queue. What the approver is being
    shown right now is no queue at all, and a token from an earlier prompt would
    otherwise outlive the render that replaced it — the tool would quote a queue
    the human is no longer looking at.

    Every lane of the session, not only the one being rendered: a prompt that
    cannot say which lane it is addressing cannot say which lane's binding is
    still good, and the two other no-queue returns leave the lane's own bridge
    unread, which says nothing about the other lane either.

    Nulled rather than deleted, so the file still says which lane it belongs to
    and the tool's warning can name a file that exists. A null token and a
    missing stamp mean the same thing to the tool: send nothing.

    Scoped to this session by name prefix — another session's stamps describe a
    queue this render never looked at.
    """
    try:
        if _target_state is None:
            return
        session = _target_state.session_key()
        if not session:
            return
        directory = _target_state.resolve_state_dir(hook_input)
        if not directory:
            return
        prefix = f"{QUEUE_START_APPROVAL_PREFIX}{write_approval_session_slug(session)}_"
        for name in _approval_stamps_in(directory, prefix):
            path = os.path.join(directory, name)
            try:
                with open(path, encoding="utf-8") as handle:
                    existing = json.load(handle)
            except (OSError, ValueError):
                existing = None
            lane = existing.get("lane") if isinstance(existing, dict) else None
            try:
                _write_stamp(
                    path,
                    {
                        "lane": lane if isinstance(lane, str) and lane else None,
                        "plan_queue_uid": None,
                        "ts": time.time(),
                    },
                )
            except OSError:
                continue
    except Exception:
        return


def _describe_queue_start(
    tool_input: dict, config: dict, hook_input=None, read_record=None
) -> list[str]:
    """Render the start-approval prompt: everything this start would run.

    `queue_start` carries at most a lane id, so without these lines the approver
    would be asked to approve motion with no statement of what moves. A start
    drains the whole queue in order, so the whole queue is the answer.

    On a deployment with two plan lanes it also has to be the RIGHT queue: the
    lane block above the listing names the lane the start is addressed to, and
    the listing is fetched from that lane's bridge. Where no lane can be named —
    none given, one this deployment does not render — there is no queue to show
    that would be honest, and the block says why instead.

    Whatever it renders, it also leaves the binding behind it: a listing stamps
    the queue's token for the tool to quote back (:func:`_stamp_queue_start`),
    and every return that shows no queue withdraws the session's tokens
    (:func:`_null_queue_start_stamps`) so an earlier prompt's queue cannot be
    the one a later start is bound to.
    """
    situation = _lane_situation(config, hook_input, read_record)
    lane_lines, lane_key = _lane_start_lines(situation, tool_input)
    lines = list(lane_lines)
    lines.append(
        "Starting the queue runs EVERY pending item below, in order — "
        "not only the most recently added one."
    )
    if situation["multi"] and lane_key is None:
        lines.append(
            "Queue contents: not shown — this prompt cannot tell which lane's queue "
            "would start, and listing the other lane's would describe a different "
            "machine."
        )
        _null_queue_start_stamps(hook_input)
        return lines

    base_url = _lane_bridge_url(lane_key, config)
    if base_url is None:
        lines.append(_unaddressable_lane_line(lane_key))
        _null_queue_start_stamps(hook_input)
        return lines
    snapshot = _queue_snapshot(base_url)
    if snapshot is None:
        lines.append(
            "Queue contents: unavailable (the bridge could not be reached) — "
            "approving means starting a queue nobody here can see."
        )
        _null_queue_start_stamps(hook_input)
        return lines
    # A queue was listed, so there is something to bind the later start to: the
    # token of THIS read, beside the listing it belongs to.
    _stamp_queue_start(hook_input, lane_key, snapshot)
    lines.extend(_queue_item_lines(snapshot, base_url))
    return lines


def _describe_queue_stop(
    tool_input: dict, config: dict, _hook_input=None, _read_record=None
) -> list[str]:
    """Render the stop-approval prompt, whose two directions are opposites.

    A plain stop halts the queue after the running item finishes. ``cancel:
    true`` WITHDRAWS a pending stop, which resumes draining toward hardware —
    the arming direction, and the one an approver must not skim past.
    """
    base_url = _resolve_bridge_url(config)
    snapshot = _queue_snapshot(base_url)
    if tool_input.get("cancel"):
        lines = [
            "⚠  WITHDRAWS A PENDING STOP — this does not halt anything. It cancels a "
            "halt someone already requested and lets the queue keep draining toward "
            "hardware."
        ]
    else:
        lines = [
            "Requests a stop: the queue halts AFTER the running item finishes. It does "
            "NOT abort the item already in motion — if that item must stop NOW, the "
            "stop_run tool is what aborts it, and this approval is not that."
        ]
    lines.extend(_queue_activity_lines(snapshot))
    return lines


def _describe_queue_remove(
    tool_input: dict, config: dict, _hook_input=None, _read_record=None
) -> list[str]:
    """Render the removal-approval prompt: name the item being dropped.

    The queue server parks an interrupted plan at the front of the queue
    precisely so a human decides its fate — this prompt IS that decision, so
    it has to name the plan, not just the uid. Removal discards pending work
    and runs nothing; the plan can only run again by being re-staged and
    enqueued afresh, each with its own gate.
    """
    uid = tool_input.get("uid") if isinstance(tool_input, dict) else None
    lines = [
        "Removes ONE pending item from the queue — it will not run. This never "
        "touches the plan already in motion (that is stop_run), and running the "
        "removed plan again would need a fresh, separately-gated enqueue."
    ]
    base_url = _resolve_bridge_url(config)
    snapshot = _queue_snapshot(base_url)
    if isinstance(snapshot, dict) and uid:
        shown_uid = _sanitize_label(uid)
        for item in snapshot.get("items") or []:
            if isinstance(item, dict) and item.get("item_uid") == uid:
                name = item.get("name") or "?"
                result = item.get("result")
                exit_status = result.get("exit_status") if isinstance(result, dict) else None
                if exit_status:
                    lines.append(
                        f"Item: {_sanitize_label(name)} (uid {shown_uid}) — already ran and "
                        f"ended {_prompt_text(exit_status)}; the queue server re-queued it for "
                        f"exactly this decision, and removing it is what unblocks "
                        f"every refused start."
                    )
                else:
                    lines.append(
                        f"Item: {_sanitize_label(name)} (uid {shown_uid}) — pending, never ran."
                    )
                break
        else:
            lines.append(
                f"Item uid {shown_uid} is not in the pending queue right now — the removal "
                f"will be refused by the manager unless the queue changes first."
            )
    return lines


def _describe_stop_run(
    _tool_input: dict, config: dict, _hook_input=None, _read_record=None
) -> list[str]:
    """Render the abort-approval prompt: what an abort costs, and what is running.

    This is the emergency halt for a plan already moving hardware, so the
    prompt has to be honest in BOTH directions. It is not a routine stop — the
    remaining points are discarded and a device without a stop command keeps
    moving — and it is also not something to hesitate over when a machine
    needs stopping. Naming what is running is what lets the approver tell which
    situation they are in.
    """
    base_url = _resolve_bridge_url(config)
    snapshot = _queue_snapshot(base_url)
    lines = [
        "⚠  ABORTS THE PLAN THAT IS RUNNING NOW — this is the emergency stop, not a "
        "queue halt. The running plan's remaining points are discarded, the data "
        "already collected is kept, and an abort returns nothing to a starting "
        "position. A device with a stop command is sent it; one without keeps moving "
        "to its target."
    ]
    lines.extend(_queue_activity_lines(snapshot))
    return lines


# Tool short-name -> the describer that renders its approval detail. Keyed by
# the same names `osprey.bluesky_tool_names` registers (QUEUE_ADD/QUEUE_START/
# QUEUE_STOP/STOP_RUN); this hook is deployed standalone and cannot import
# them, so the drift guard in tests/registry/test_gate_wiring.py pins these
# literals against the constants.
_QUEUE_DESCRIBERS = {
    "queue_add": _describe_queue_add,
    "queue_start": _describe_queue_start,
    "queue_stop": _describe_queue_stop,
    "queue_remove": _describe_queue_remove,
    "stop_run": _describe_stop_run,
}


def _gallery_base_url(config: dict) -> str:
    """Resolve the artifact gallery's base URL from *config* and the environment.

    Prefers the framework's shared derivation so the per-user
    ``OSPREY_ARTIFACT_SERVER_PORT`` override multi-user deployments export is
    honoured here exactly as it is by the launcher that binds the port.

    This hook is rendered into projects that may run against a different osprey
    install than the one it shipped with, so the import is lazy and a failure
    falls back to the same resolution order done inline: the per-user env
    override, then the config section's own port, then the gallery's slot at
    this config's port base. Never raises.

    Args:
        config: The loaded ``config.yml`` mapping.

    Returns:
        The gallery's base URL, or ``""`` when the port cannot be derived at
        all — no env override, no configured port, and no importable osprey to
        take the layout from. The caller renders no gallery link for that.
    """
    try:
        from osprey.registry.web import resolve_web_server_base_url

        return resolve_web_server_base_url("artifact", config)
    except Exception:
        art_config = config.get("artifact_server") or {}
        host = art_config.get("host") or "127.0.0.1"
        port = (
            os.environ.get("OSPREY_ARTIFACT_SERVER_PORT")
            or art_config.get("port")
            or _layout_port("artifact", config)
        )
        return f"http://{host}:{port}" if port else ""


# ---------------------------------------------------------------------------
# Approval preview: the notebook an `execute` ask puts in front of the operator
# ---------------------------------------------------------------------------
# An `execute` ask saves the code under review as a notebook, which says
# "Pending approval". The answer then settles that notebook through the ask
# stamp (see "The answer to an ask" above): a PostToolUse or PostToolUseFailure
# for the call says it ran or failed, and a Stop that finds the stamp still
# unconsumed says it did not run. The pinned CLI emits no outcome event for a
# person's "No" (a rejected call gets an error tool result and no hook runs),
# and PermissionDenied fires only for auto-mode classifier denials, so the
# decline is read at Stop.

#: The ask-stamp field that names the review notebook's artifact id.
REVIEW_ARTIFACT_KEY = "review_artifact_id"

_REVIEW_TITLE = "Approval preview"
_REVIEW_FILENAME = "approval_preview.ipynb"
_REVIEW_PENDING = "pending approval"

#: How each outcome reads in a review. A call that ran or failed may then name its approver.
_REVIEW_OUTCOME_WORDS = {
    "ran": "ran",
    "failed": "failed",
    "not_run": "not run: declined or interrupted at the prompt",
}


#: The settle a run's stored result head implies, by its ``run_status``.
_SETTLE_FOR_RUN_STATUS = {"succeeded": "ran", "failed": "failed", "not_run": "not_run"}


#: The artifact-metadata field holding what the code review said about the previewed code.
_REVIEW_FINDINGS_KEY = "code_review"


def _review_notebook_bytes(code: str, exec_mode: str, state: str, review=None) -> bytes:
    """The review notebook for *code*, its status line reading *state*.

    *review* is what the code review said ahead of the prompt, when it ran. It is
    fenced as the reviewer's own message fences code: the reasons are a model's
    text, and a line of them must not be able to pass for a status line.
    """
    import nbformat

    from osprey.services.code_review.contract import fenced

    status = state[:1].upper() + state[1:]
    header = (
        f"# {_REVIEW_TITLE}\n\n**Mode:** `{exec_mode or 'unspecified'}`  \n**Status:** {status}  \n"
    )
    if review:
        header += f"\n**Code review**\n\n{fenced(review)}\n"
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [
        nbformat.v4.new_markdown_cell(header),
        nbformat.v4.new_code_cell(code),
    ]
    return str(nbformat.writes(notebook)).encode()


def _review_description(exec_mode: str, state: str) -> str:
    """The gallery line for a review in *state*."""
    return f"Code {state} (mode: {exec_mode or 'unspecified'})"


def _review_outcome_state(outcome: str, stamp) -> str:
    """How a review reads once its call has *outcome* (``ran``, ``failed`` or ``not_run``).

    A call that ran or failed names who approved it, where the stamp says so: an
    operator shown a prompt, or the dispatch policy. Under a permission mode that
    shows no prompt the state claims no approval at all.
    """
    words = _REVIEW_OUTCOME_WORDS[outcome]
    if outcome == "not_run":
        return words
    if _approved_call_note(stamp) is not None:
        return f"{words} after operator approval"
    if stamp.get("approver") == "dispatch_policy":
        return f"{words} after dispatch-policy approval"
    return words


def _create_pre_execution_notebook(
    code: str, exec_mode: str, config: dict, review=None, tool_use_id=None, session_id=None
) -> tuple[str | None, str | None]:
    """Save the review notebook for *code* as ``(gallery URL, artifact id)``.

    Either part may be ``None``: the URL when no gallery address can be derived,
    the id when the notebook could not be saved. Failures are silently swallowed,
    because notebook creation must never break approval.

    *review* is what the code review said ahead of the prompt, kept in the
    entry's metadata so that settling the notebook can write it out again.
    *tool_use_id* is the asked call's id: a valid one files the notebook as
    that run's ``preview`` part (``exec_id``); anything else leaves it standing alone.
    *session_id* is the hook payload's session, passed on to the gallery focus.
    """
    artifact_id = None
    try:
        from osprey.stores.artifact_store import RUN_RECORD_KEY, ArtifactStore

        call_id = _valid_tool_use_id(tool_use_id) or ""
        metadata = {"exec_mode": exec_mode or "", RUN_RECORD_KEY: True, "run_part": "preview"}
        if call_id:
            metadata["call_id"] = call_id
        if review:
            metadata[_REVIEW_FINDINGS_KEY] = review
        # The hook is a one-shot process, so it must not start a gallery of its
        # own: a gallery already running picks the notebook up from the shared store.
        store = ArtifactStore(auto_launch=False)
        entry = store.save_file(
            file_content=_review_notebook_bytes(code, exec_mode, _REVIEW_PENDING, review),
            filename=_REVIEW_FILENAME,
            artifact_type="notebook",
            title=_REVIEW_TITLE,
            description=_review_description(exec_mode, _REVIEW_PENDING),
            mime_type="application/x-ipynb+json",
            tool_source="osprey_approval",
            metadata=metadata,
            exec_id=call_id,
        )
        artifact_id = entry.id

        # Build gallery URL and bring the notebook into focus
        base_url = _gallery_base_url(config)
        if not base_url:
            # No derivable gallery address; the notebook is saved, but a link
            # to a port nobody is serving would be worse than no link.
            return None, artifact_id

        # Fire-and-forget POST to switch gallery focus to this notebook
        _focus_artifact(base_url, artifact_id, session_id)

        return f"{base_url}#focus", artifact_id
    except Exception:
        return None, artifact_id


def _settle_review(stamp, outcome: str) -> None:
    """Rewrite an asked call's review notebook to say how the call ended. Never raises.

    Only the status line and the gallery description change: the code and the mode
    are read back from the notebook and written again as they were. A stamp with no
    review id, or a review no longer in the store, is left alone.

    When the run's result head is already stored, its ``run_status`` decides the
    outcome (a ``PostToolUseFailure`` for a call the executor refused before launch
    reads ``not_run``). The outcome is merged into the entry's metadata as
    ``settled``, keeping every other writer's keys.
    """
    try:
        artifact_id = stamp.get(REVIEW_ARTIFACT_KEY)
        if not isinstance(artifact_id, str) or not artifact_id:
            return
        import nbformat

        from osprey.stores.artifact_store import ArtifactStore

        store = ArtifactStore(auto_launch=False)
        entry = store.get_entry(artifact_id)
        if entry is None:
            return
        notebook = nbformat.reads(
            (store.artifact_dir / entry.filename).read_text(encoding="utf-8"), as_version=4
        )
        code = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
        exec_mode = entry.metadata.get("exec_mode", "")
        group = store.run_group(entry.exec_id) if entry.exec_id else None
        if (
            group is not None
            and group.run_status is not None
            and group.roles.get(group.head_id) == "result"
        ):
            outcome = _SETTLE_FOR_RUN_STATUS.get(group.run_status, outcome)
        state = _review_outcome_state(outcome, stamp)
        store.replace_file(
            artifact_id,
            _review_notebook_bytes(
                code, exec_mode, state, entry.metadata.get(_REVIEW_FINDINGS_KEY)
            ),
            description=_review_description(exec_mode, state),
        )
        store.merge_entry_metadata({artifact_id: {"settled": outcome}})
    except Exception:
        return


# ---------------------------------------------------------------------------
# Code review ahead of the prompt
# ---------------------------------------------------------------------------
# An `execute` or `execute_file` ask in a reviewed mode has its code read by the
# code review before the operator sees the prompt, the way the notebook hook
# reads a cell before it lands. The core in `osprey.services.code_review` builds
# the request, runs the reviewer and words every result; this section adapts
# that to the ask. A block in blocking mode denies the call and asks nobody.
# Every other answer goes onto the prompt and into the Approval preview, and
# the ask stamp carries the digest of the reviewed code with what the agent is
# told, so the executor's own review — the backstop for a run no prompt saw —
# does not read the same code twice.
#
# Anything short of a verdict leaves the ask exactly as it was and the executor's
# review in place: no `osprey` on this interpreter, a section that cannot be
# read, a file the tool will refuse, a budget with no room. A reviewer that did
# not answer is an outcome of its own and takes the level's word for it, as it
# does on every surface: denied in blocking mode, asked with the note in advisory
# mode and left unstamped, so the executor tries again.
#
# A review an admin switched off in the terminal is not run: the prompt and the
# activity feed say so, the skip is recorded, and nothing is stamped, so the
# executor asks the switch again before the launch.

#: The tools whose code this hook reviews ahead of the ask.
_REVIEWED_TOOLS = frozenset({"execute", "execute_file"})

#: What this hook keeps of its `--budget` for the prompt itself; the review gets
#: the rest. Equal to the budget an unreviewed ask renders with, which is what
#: the render adds the review's deadline on top of.
_REVIEW_PROMPT_OVERHEAD_S = 5.0

#: The execution mode a call that names none runs in: the executor's default.
_DEFAULT_EXECUTION_MODE = "readonly"

#: The activity kind a review notice is filed under, as the executor files it.
_REVIEW_ACTIVITY_KIND = "review"


def _script_text(tool_input, hook_input):
    """The text `execute_file` would run, read as the tool reads it, or ``None``.

    A relative path is anchored on the repo root, as the tool anchors it; a path
    outside the root, not a ``.py`` file, unreadable or empty is one the tool
    refuses, so there is nothing to review ahead of a prompt it will never need.
    """
    path = tool_input.get("file_path")
    if not isinstance(path, str) or not path.strip():
        return None
    try:
        root = Path(get_repo_root(hook_input)).resolve()
        target = Path(path)
        if not target.is_absolute():
            target = root / target
        resolved = target.resolve()
        if not resolved.is_relative_to(root) or resolved.suffix != ".py":
            return None
        text = resolved.read_text("utf-8")
    except (OSError, ValueError, RuntimeError):
        return None
    return text if text.strip() else None


def _reviewed_code(builtin, tool_input, hook_input):
    """``(code, script arguments)`` this ask would have reviewed, or ``None``."""
    if builtin == "execute":
        code = tool_input.get("code")
        return (code, ()) if isinstance(code, str) and code.strip() else None
    text = _script_text(tool_input, hook_input)
    if text is None:
        return None
    args = tool_input.get("script_args")
    return text, tuple(str(arg) for arg in args) if isinstance(args, (list, tuple)) else ()


def _review_prompt_lines(outcome) -> list[str]:
    """What the operator reads about the review, one line per reason.

    Each reason is a model's text and is kept to one line, so none can pass for
    a line of the prompt itself. The suggested revision goes to the agent, not
    onto the prompt.
    """
    from osprey.services.code_review.contract import ReviewSwitchedOff, ReviewVerdict
    from osprey.services.code_review.review import switched_off_phrase

    result = outcome.result
    if isinstance(result, ReviewSwitchedOff):
        phrase = _sanitize_label(switched_off_phrase(result))
        return [f"Code review: skipped, {phrase}; the code runs unreviewed if approved."]
    if not isinstance(result, ReviewVerdict):
        return [f"Code review: did not run ({result.kind}); the code runs unreviewed if approved."]
    headline = f"Code review: {result.verdict}"
    if result.verdict == "block":
        headline += " (advisory mode: the code may still run)"
    lines = [headline]
    lines.extend(f"  - {_sanitize_label(reason)}" for reason in result.reasons if reason.strip())
    if result.suggested_revision and result.suggested_revision.strip():
        lines.append("  The reviewer suggested a revision, which the agent receives.")
    return lines


def _record_review(hook_input, short_name, outcome, request) -> None:
    """File the review's value-free record and tell the operator's activity feed.

    One record per review, passes included, as on every surface; the notice goes
    out for everything but a pass. Neither may cost the prompt.
    """
    from osprey.services.code_review.review import audit_fields, notice_text

    fields = audit_fields(outcome, request)
    log_hook("approval", hook_input, status=fields.decision, detail=fields.detail)
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=fields.decision,
            subject=fields.subject,
            reason=fields.reason,
            detail=fields.detail,
        )
    notice = notice_text(outcome, request)
    if notice:
        with contextlib.suppress(Exception):
            from osprey.mcp_server.http import notify_agent_activity

            notify_agent_activity(short_name, _REVIEW_ACTIVITY_KIND, detail=notice)


def _deny_reviewed(message) -> None:
    """Deny the call with what the review said, and exit 0. Does not return."""
    json.dump(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": message,
            }
        },
        sys.stdout,
    )
    sys.exit(0)


def _review_before_ask(hook_input, tool_name, short_name, tool_input):
    """Review the code an ask is about, ahead of the prompt.

    Returns ``(prompt lines, stamp fields, text for the preview)``, all empty when
    nothing was reviewed. Exits with a deny when the review stops the code.

    The reviewer's own time comes out of ``--budget``, less what the prompt keeps
    for itself; a render that leaves no room (one from before the review existed)
    reviews nothing here and leaves it to the executor.
    """
    nothing: tuple[list, dict, None] = [], {}, None
    builtin = builtin_tool_name(tool_name)
    if builtin not in _REVIEWED_TOOLS:
        return nothing
    try:
        from osprey.services.code_review.settings import (
            load_review_settings,
            read_review_config,
        )

        settings = load_review_settings(config=read_review_config(locate_osprey_config(hook_input)))
    except Exception:
        return nothing
    if not settings.enabled:
        return nothing
    mode = tool_input.get("execution_mode") or _DEFAULT_EXECUTION_MODE
    if mode not in settings.modes:
        return nothing
    reviewed = _reviewed_code(builtin, tool_input, hook_input)
    if reviewed is None:
        return nothing
    code, script_args = reviewed
    time_limit = min(
        settings.time_limit, _parse_hook_budget(sys.argv[1:]) - _REVIEW_PROMPT_OVERHEAD_S
    )
    if time_limit <= 0:
        return nothing

    try:
        import asyncio
        import dataclasses

        from osprey.services.code_review.contract import SURFACE_EXECUTE, ReviewRequest
        from osprey.services.code_review.review import (
            ACTION_REFUSE,
            agent_message,
            review_code,
            skip_switched_off,
        )
        from osprey.services.code_review.stamp import reviewed_fields
        from osprey.services.code_review.switch import switched_off

        description = tool_input.get("description")
        request = ReviewRequest(
            surface=SURFACE_EXECUTE,
            code=code,
            subject=tool_name,
            description=description if isinstance(description, str) and description else None,
            mode=mode,
            script_args=script_args,
        )
        asked = time.monotonic()
        off = switched_off()
        # The switch read spends the budget too; the review gets what it left, and
        # with nothing left the executor reviews before the launch.
        time_limit -= time.monotonic() - asked
        if off is not None:
            outcome = skip_switched_off(off, settings.level)
        elif time_limit <= 0:
            return nothing
        else:
            outcome = asyncio.run(
                review_code(
                    request,
                    dataclasses.replace(settings, time_limit=time_limit),
                    repo_root=Path(get_repo_root(hook_input)),
                    render_dir=locate_osprey_config(hook_input).parent,
                )
            )
    except Exception:
        return nothing

    _record_review(hook_input, short_name, outcome, request)
    if outcome.action == ACTION_REFUSE:
        _deny_reviewed(agent_message(outcome))
    lines = _review_prompt_lines(outcome)
    return lines, reviewed_fields(code, outcome), "\n".join(lines)


# ---------------------------------------------------------------------------
# Write posture: does the write verdict allow the machine THIS call writes to
# ---------------------------------------------------------------------------
# Both questions are the stdlib twin's, asked exactly as `osprey_writes_check`
# asks them, so the deny and the missing prompt can never disagree about one
# call: `hook_write_target` places the call on a machine, and `write_verdict`
# answers for that machine.
#
# THE RULE THIS FILE OBEYS: DEFER IS ONLY SAFE WHERE A REFUSAL IS GUARANTEED.
# Deferring emits no decision, so the call proceeds unless some other layer
# refuses it. There are exactly two guarantors, and they cover different tools:
#
# * `osprey_writes_check` denies every write tool it does not carve out by lane
#   wherever the verdict refuses, and wherever the call cannot be placed. On the
#   pinned Claude Code that deny also holds over an "ask" from this hook:
#   scenario (b) of tests/e2e/claude_code/test_chat_approval_gates_scripted.py
#   shows no card and no run;
# * `queue_start` refuses in-tool, before its bridge is called, whenever its
#   bound lane's verdict refuses. `writes_check` allows every lane-addressed
#   tool, so for a start THAT gate is the only guarantor, and it only fires once
#   the lane is placed. A start whose lane cannot be placed keeps its prompt.

#: Queue tools are addressed by lane rather than by the session's target, and
#: only a START is gated on its lane's verdict in-tool. `queue_add` stages work
#: tokenless unless that verdict allows, and a plain stop is ungated everywhere by
#: design; `writes_check` denies neither, so neither is ever deferred: a prompt
#: that vanished on a tool nobody denies would be a gate removed.
_QUEUE_TOOL_PREFIX = "queue_"
_LANE_ADDRESSED_TOOL = "queue_start"


def _unanswerable_posture(builtin):
    """The posture to assume when the question could not be answered at all.

    Refused (a defer) wherever `osprey_writes_check` is guaranteed to deny, so
    the two layers compose into a refusal rather than into a gap. The
    lane-addressed start is the exception: `writes_check` allows every
    lane-addressed tool, and the tool's own gate cannot fire on a lane nobody
    placed, so a defer there would be an allow with no prompt at all.
    """
    return None if builtin == _LANE_ADDRESSED_TOOL else False


def _call_write_posture(config, tool_name, tool_input, hook_input):
    """Whether the write verdict allows what this call writes to. Never raises.

    ``True`` allowed, ``False`` refused (``main`` defers), and ``None`` for every
    shape that must keep normal approval: a tool that is not a write, a readonly
    execution, a queue tool other than a start, and a start whose lane cannot be
    placed.

    Everything the answer depends on (the write-tool list, the config, the
    record, the lane map) sits inside one ``try``, and a failure resolves the way
    :func:`_unanswerable_posture` describes rather than propagating: an uncaught
    exception here would exit non-zero with no JSON and let the call through
    with neither a prompt nor a decision.

    The queue carve-outs are the framework's queue tools only
    (:func:`builtin_tool_name`); an application or facility tool of the same
    name is a write like any other.
    """
    builtin = builtin_tool_name(tool_name)
    try:
        if not is_write_tool(tool_name, write_tools()):
            return None
        if not is_write_call(tool_name, tool_input):
            return None
        if (
            builtin is not None
            and builtin.startswith(_QUEUE_TOOL_PREFIX)
            and builtin != _LANE_ADDRESSED_TOOL
        ):
            return None

        if _target_state is None:
            # The twin holds the classifier and the verdict, so a render
            # without it cannot answer. It is rendered beside this file by the
            # same build, so this is theoretical rather than an upgrade path.
            return _unanswerable_posture(builtin)

        placed = _target_state.hook_write_target(config, tool_name, hook_input)
        if placed is None:
            return None
        if placed is _target_state.UNRESOLVED:
            # A write the twin cannot place is one `osprey_writes_check` denies
            # (``posture_unknown`` when the record root was guessed, otherwise
            # the verdict on no machine), so a prompt there would ask the human
            # to approve a call the next hook refuses. A start whose lane cannot
            # be placed (no lane named on a multi-lane render, a lane the render
            # does not carry, a lane serving no known target) keeps its prompt.
            return _unanswerable_posture(builtin)
        section = config.get("control_system") if isinstance(config, dict) else None
        return _target_state.write_verdict(
            section, placed, hook_input=hook_input, config=config
        ).allowed
    except Exception:
        return _unanswerable_posture(builtin)


def _governed_position(config, tool_name, tool_input, hook_input):
    """The switch position deciding a governed write, or ``None``. Never raises.

    ``"asked"`` or ``"allowed"`` for a write the verdict allows. Places
    ``queue_add`` as :func:`~osprey_target_state.hook_write_target` does, unlike
    :func:`_call_write_posture`, which leaves it out because it must never defer.
    ``None`` for a write that cannot be placed or is refused without a defer, and
    for any failure: ``main`` puts those to a person.
    """
    try:
        if _target_state is None or not is_write_call(tool_name, tool_input):
            return None
        placed = _target_state.hook_write_target(config, tool_name, hook_input)
        if placed is None or placed is _target_state.UNRESOLVED:
            return None
        section = config.get("control_system") if isinstance(config, dict) else None
        verdict = _target_state.write_verdict(section, placed, hook_input=hook_input, config=config)
        return verdict.position if verdict.allowed else None
    except Exception:
        return None


#: Spellings of a direct client-library write that no reading makes innocent,
#: as ``(label, pattern)``. The executor's runtime block refuses every one of
#: them in a readwrite run anyway, so asking a human to approve code that is
#: certain to be refused only spends their attention. The patterns run over the
#: token stream with comments and string text removed (see
#: :func:`_code_tokens`), joined by single spaces, so each one tolerates
#: whitespace between tokens. Order matters only for the label: the qualified
#: spellings come before the bare ``caput(`` they also match.
#:
#: Deliberately absent: ``write_channel`` / ``write_channels``, the sanctioned
#: path; a bare ``.put(``, which also names ``queue.put`` and every other
#: container in ordinary analysis code; and the PVAccess puts (a p4p
#: ``ctxt.put(``, a pvaPy ``Channel.put``), which the connector cannot carry
#: yet, so the runtime limits-checks them instead of refusing them. A pvaPy
#: channel opened on ``pvaccess.CA`` is refused at runtime, but which provider
#: a channel was opened on is not something its put's spelling says. All keep
#: the ask.
_RAW_CLIENT_WRITE_SPELLINGS = (
    ("epics.caput(", re.compile(r"\bepics\s*\.\s*caput\s*\(")),
    ("aioca.caput(", re.compile(r"\baioca\s*\.\s*caput\s*\(")),
    ("caput_many(", re.compile(r"\bcaput_many\s*\(")),
    ("caput(", re.compile(r"\bcaput\s*\(")),
    ("PV(...).put(", re.compile(r"\bPV\s*\(.*?\)\s*\.\s*put\s*\(")),
    ("write_door", re.compile(r"\bwrite_door\b")),
    ("open_door", re.compile(r"\bopen_door\b")),
)

#: Token types whose text is data, not code. ``FSTRING_MIDDLE`` (3.12+) and
#: ``TSTRING_MIDDLE`` (3.14+) are the literal text of an f-/t-string; the
#: expressions inside its braces are ordinary tokens and stay. Before 3.12 an
#: f-string is one ``STRING`` token and goes whole.
_DATA_TOKEN_TYPES = frozenset(
    t
    for t in (
        tokenize.COMMENT,
        tokenize.STRING,
        getattr(tokenize, "FSTRING_MIDDLE", None),
        getattr(tokenize, "TSTRING_MIDDLE", None),
    )
    if t is not None
)

#: The deny text. The hook cannot import ``osprey_connectors``, so it restates
#: the runtime refusal's marker and remedy literally.
_RAW_CLIENT_WRITE_REASON = (
    "raw client write refused: `{spelling}` reaches the control system around "
    "osprey.runtime and bypasses the reference monitor. Use "
    "osprey.runtime.write_channel(address, value) or "
    "osprey.runtime.write_channels({{address: value, ...}}) so limits and "
    "approval apply."
)
_RAW_CLIENT_WRITE_AUDIT_REASON = "raw_client_write"

#: The deny text for an approval switch that is not true or false, and for an
#: ``approval`` section that is not a mapping. The hook is deployed standalone,
#: so it restates the build's sentence (``build_posture_check``) literally.
_APPROVAL_CONFIG_INVALID_REASON = (
    "approval.enabled is {value!r}, not true or false; "
    "set approval.enabled to true or false in profile.yml and rebuild"
)
_APPROVAL_SECTION_INVALID_REASON = (
    "approval is {value!r}, not a mapping; "
    "set approval.enabled to true or false in profile.yml and rebuild"
)
_APPROVAL_CONFIG_INVALID_AUDIT_REASON = "approval_config_invalid"

# ---------------------------------------------------------------------------
# Store-naming code: executor code that spells the posture store's path
# ---------------------------------------------------------------------------
# Executor code whose text spells a path of the posture store (``_names_store``)
# runs only on a person's approval. The python executor applies the same rule again
# before it spawns (``executor._check_store_path``); both read the one marker
# tuple, ``refusals.STORE_PATH_MARKERS``, which the twin restates.

#: The executor tools whose code the store-path check reads. ``execute_file``
#: carries a path, not code: the executor reads the file it is about to run.
_STORE_PATH_TOOLS = frozenset({"execute"})

#: The marker tuple when the twin is missing from an older render. Restated
#: from ``refusals.STORE_PATH_MARKERS``; a test pins it equal.
_FALLBACK_STORE_PATH_MARKERS = ("control_target", "control_context.json")

#: The deny text for store-naming code no person can approve, word for word
#: the executor's refusal (``executor.STORE_PATH_REFUSAL``).
_STORE_PATH_REASON = (
    "not run: this code names the posture store, which only a call a person "
    "approves may touch, and no person is asked here (approval_missing). Remove "
    "the store's name from the code, or run it where approval asks."
)
_STORE_PATH_AUDIT_REASON = "store_path"

#: The approval policy under which an action never runs for this login.
_REFUSE_POLICY = "refuse"

#: The sentence a refused action is denied with: the assistant passes it on, so
#: it says the action is refused for this login and who can change that.
_REFUSED_POLICY_REASON = (
    "This action never runs for this login; the deployment admin can change that "
    "in Settings, Permissions."
)
_REFUSED_POLICY_AUDIT_REASON = "policy_refuse"


def _store_path_markers():
    """The posture store's path spellings, from the twin when it is rendered."""
    markers = getattr(_target_state, "STORE_PATH_MARKERS", None)
    return tuple(markers) if markers else _FALLBACK_STORE_PATH_MARKERS


def _names_store(code) -> bool:
    """Whether *code* spells a path of the posture store, anywhere in its text.

    Case-sensitive. The record's file name counts wherever it stands. The
    directory's name counts as a whole word in a string literal, as Python
    reads it, or in a comment, so a path joined by a call or by ``/`` counts.
    It does not count as an identifier (a variable, a keyword argument),
    inside a longer name (a tool's name), or as the whole of a dict key, a
    subscript key or the key of a ``.get()`` call. Code that is not valid Python counts when the word is in
    it. A path assembled at run time is not caught.
    """
    if not isinstance(code, str) or not code:
        return False
    directory, record = _store_path_markers()
    if record in code:
        return True
    if directory not in code:
        return False
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(directory)}(?![A-Za-z0-9_])")
    try:
        tree = ast.parse(code)
        comments = [
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(code).readline)
            if tok.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError, ValueError):
        return True
    if any(word.search(comment) for comment in comments):
        return True
    keys: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys.update(id(key) for key in node.keys)
        elif isinstance(node, ast.Subscript):
            keys.add(id(node.slice))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
        ):
            keys.add(id(node.args[0]))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        if not isinstance(value, str) or (id(node) in keys and value == directory):
            continue
        if word.search(value):
            return True
    return False


def _deny_store_path(hook_input, tool_name):
    """Emit the store-path deny and exit 0. Does not return.

    A refusal, not an answer to an ask, so it is filed as ``refused``. Both
    filesystem touches are wrapped and happen before the exit: an unwritable
    log or audit zone costs a record, never the decision.
    """
    # logging must never cost the deny
    with contextlib.suppress(Exception):
        log_hook("approval", hook_input, status="deny", detail=_STORE_PATH_AUDIT_REASON)
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=tool_name,
            reason=_STORE_PATH_AUDIT_REASON,
        )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": _STORE_PATH_REASON,
        }
    }
    json.dump(output, sys.stdout)
    sys.exit(0)


def _code_tokens(code):
    """The source as space-joined code tokens, or ``None`` if it does not tokenize.

    Comments and string text are dropped, so a spelling that only appears in
    prose or data never matches. ``None`` means "no verdict": the caller keeps
    its ordinary flow, and the runtime block still stands behind it.
    """
    try:
        return " ".join(
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(code).readline)
            if tok.type not in _DATA_TOKEN_TYPES
        )
    except Exception:
        return None


def _raw_client_write_spelling(code):
    """The label of the first raw client-write spelling in *code*, or ``None``."""
    if not isinstance(code, str) or not code:
        return None
    stream = _code_tokens(code)
    if stream is None:
        return None
    for label, pattern in _RAW_CLIENT_WRITE_SPELLINGS:
        if pattern.search(stream):
            return label
    return None


def _deny_raw_client_write(hook_input, tool_name, spelling):
    """Emit the raw-client-write deny and exit 0. Does not return.

    A refusal, not an answer to an ask, so it is filed as ``refused``. Both
    filesystem touches are wrapped and happen before the exit: an unwritable
    log or audit zone costs a record, never the decision.
    """
    detail = f"spelling={spelling}"
    # logging must never cost the deny
    with contextlib.suppress(Exception):
        log_hook("approval", hook_input, status="deny", detail=f"raw_client_write {detail}")
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=tool_name,
            reason=_RAW_CLIENT_WRITE_AUDIT_REASON,
            detail=detail,
        )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": _RAW_CLIENT_WRITE_REASON.format(spelling=spelling),
        }
    }
    json.dump(output, sys.stdout)
    sys.exit(0)


def _deny_refused_policy(hook_input, tool_name):
    """Emit the deny for an action whose policy is ``refuse`` and exit 0. Does not return.

    An explicit deny, not a missing decision, so a dispatch run, whose backstop
    allows its trigger-listed tools, honours the same rule. Filed as
    ``refused``; both filesystem touches are wrapped and happen before the
    exit, so an unwritable log or audit zone costs a record, never the decision.
    """
    # logging must never cost the deny
    with contextlib.suppress(Exception):
        log_hook("approval", hook_input, status="deny", detail=_REFUSED_POLICY_AUDIT_REASON)
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=tool_name,
            reason=_REFUSED_POLICY_AUDIT_REASON,
            detail=_REFUSED_POLICY_REASON,
        )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": _REFUSED_POLICY_REASON,
        }
    }
    json.dump(output, sys.stdout)
    sys.exit(0)


def _deny_approval_config_invalid(hook_input, tool_name, reason):
    """Emit the deny for an approval section no reader can trust and exit 0. Does not return.

    A refusal, not an answer to an ask, so it is filed as ``refused``. Both
    filesystem touches are wrapped and happen before the exit: an unwritable
    log or audit zone costs a record, never the decision.
    """
    # logging must never cost the deny
    with contextlib.suppress(Exception):
        log_hook(
            "approval", hook_input, status="deny", detail=_APPROVAL_CONFIG_INVALID_AUDIT_REASON
        )
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=tool_name,
            reason=_APPROVAL_CONFIG_INVALID_AUDIT_REASON,
            detail=reason,
        )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    json.dump(output, sys.stdout)
    sys.exit(0)


# ---------------------------------------------------------------------------
# Guarded runs: the target's run lock
# ---------------------------------------------------------------------------
# A readwrite `execute` / `execute_file` and every `pyaml_measure` and
# `pyaml_apply` run under the control target's run lock. The prompt binds the
# call to its target (`approved_target`); the run alone refuses a held target.

#: The tool argument that carries the approved target.
_APPROVED_TARGET_KEY = "approved_target"

#: The most setpoint addresses an approval prompt lists. A measurement stepping
#: more is refused: no approval is asked for a list the prompt cannot show in
#: full.
_PROMPT_MAX_LISTED = 500


class _MeasureRefused(Exception):
    """The measurement is refused before any human is asked.

    Attributes:
        reason: The deny text the agent sees.
        audit_reason: The reason filed on the audit trail.
    """

    def __init__(self, reason: str, audit_reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.audit_reason = audit_reason


def _prompt_text(value) -> str:
    """*value*, a string from the agent's input or the build's block, as one line of printable ASCII.

    JSON-quoted, so every control and format character is escaped and two
    different strings never render alike.
    """
    return json.dumps(value)


def _guarded_run_target(hook_input, read_record) -> str:
    """The control target a guarded run of this call is on.

    The recorded target, from the same read the prompt's ``Target:`` line is
    rendered from; with no usable record, the deployment's default target.
    """
    record = read_record()
    target = _target_state.selected_target(record) if _target_state is not None else None
    if not isinstance(target, str):
        return _default_target(load_osprey_config(hook_input))
    return target


def _guarded_run_binding(hook_input, read_record) -> dict[str, str]:
    """The input binding for a call that runs under the target's run lock.

    The binding names the target the call is approved for. The prompt never
    opens the target's run directory: the run alone refuses a held target,
    naming its holder.

    Returns:
        The ``approved_target`` value the call's input carries.
    """
    return {_APPROVED_TARGET_KEY: _guarded_run_target(hook_input, read_record)}


def _deny_measure(hook_input, tool_name, refusal):
    """Emit a measurement refusal as a deny and exit 0. Does not return.

    Filed as ``refused``, like every refusal this hook makes before asking;
    an unwritable log or audit zone costs the record, never the decision.
    """
    # logging must never cost the deny
    with contextlib.suppress(Exception):
        log_hook("approval", hook_input, status="deny", detail=refusal.audit_reason)
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=tool_name,
            reason=refusal.audit_reason,
        )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": refusal.reason,
        }
    }
    json.dump(output, sys.stdout)
    sys.exit(0)


def _guarded_call(hook_input, tool_input, read_record):
    """The rewritten input and binding of a readwrite call.

    A readonly call takes no run lock, so it keeps its input as the agent sent
    it (``None``) and has no binding (``None``). A readwrite call's input is the
    agent's with every approved field replaced by the binding; the binding
    alone is what the ask stamp records.
    """
    if tool_input.get("execution_mode") != "readwrite":
        return None, None
    binding = _guarded_run_binding(hook_input, read_record)
    return _bound_input(tool_input, binding), binding


def _bound_input(tool_input, binding) -> dict:
    """*tool_input* with every approved field the agent sent replaced by *binding*."""
    kept = {
        key: value
        for key, value in tool_input.items()
        if not str(key).startswith(APPROVED_FIELD_PREFIX)
    }
    return {**kept, **binding}


# ---------------------------------------------------------------------------
# Application tools: the declared approval
# ---------------------------------------------------------------------------
# An application declares how a call of each of its write tools is put to a
# person: a prompt template over the call's input and the application's state,
# the state route that state is read from, and the approved fields the call is
# bound to. The render writes each declaration into `hook_config.json` under
# `app_approvals`, keyed by the tool's full name. Every failure on this path
# refuses the call with the application's own guidance. The one part a prompt may
# leave out is a list of display lines over the renderer's limits, and the prompt
# then says so in a row of the hook's own.

#: The `hook_config.json` key holding every application tool's declaration.
APP_APPROVALS_KEY = "app_approvals"

#: The rendered config list of application tools a dispatch job never runs.
_APP_DENIED_IN_JOBS = ("dispatch", "denied_app_tools")

#: The largest state body the prompt reads; a larger one refuses the call.
_APP_STATE_MAX_BYTES = 256 * 1024

#: The panel token the state fetch presents, as the web terminal exports it.
_PANEL_TOKEN_ENV = "OSPREY_PANEL_TOKEN"  # noqa: S105 -- names an environment variable
_WEB_PORT_ENV = "OSPREY_WEB_PORT"

#: The guidance shown when the declaration carries none of its own.
_APP_FALLBACK_GUIDANCE = "Check the application's approval declaration and call the tool again."

#: What the header says of every application call: the declaration cannot
#: suppress it, because the tool is in the render's write set.
_APP_WRITES_LINE = "This call writes."


class _AppRefused(Exception):
    """An application call is refused before any person is asked.

    Attributes:
        kind: ``unreachable`` or ``refused``, the guidance text it is shown with.
        detail: What failed, as one line.
    """

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


def _deny_app_call(hook_input, tool_name, reason, audit_reason):
    """Emit an application call's refusal as a deny and exit 0. Does not return."""
    # logging must never cost the deny
    with contextlib.suppress(Exception):
        log_hook("approval", hook_input, status="deny", detail=audit_reason)
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=tool_name,
            reason=audit_reason,
        )
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    json.dump(output, sys.stdout)
    sys.exit(0)


def _app_guidance(entry, kind) -> str:
    """The declaration's guidance text for *kind*, or the fallback."""
    errors = entry.get("errors") if isinstance(entry, dict) else None
    text = errors.get(kind) if isinstance(errors, dict) else None
    return text if isinstance(text, str) and text.strip() else _APP_FALLBACK_GUIDANCE


def _app_job_refusal(config, tool_name, entry) -> str | None:
    """Why a dispatch job may not run *tool_name*, or ``None`` when it may.

    A job has no panel token, so a tool that binds the application's state
    cannot be shown to anyone. The deployment's list of tools denied in jobs is
    the one the dispatch worker reads; a job whose render carries no readable
    list runs no application tool.
    """
    if entry.get("state_path"):
        return "it binds the application's live state, which a job cannot read"
    node = config
    for key in _APP_DENIED_IN_JOBS:
        node = node.get(key) if isinstance(node, dict) else None
    if not isinstance(node, list):
        return "the render's list of tools denied in jobs (dispatch.denied_app_tools) is unreadable"
    if tool_name in node:
        return "the deployment denies it in jobs (dispatch.denied_app_tools)"
    return None


def _app_state(entry, deadline) -> dict:
    """The application's state for this prompt, fetched through the web terminal.

    ``GET http://127.0.0.1:$OSPREY_WEB_PORT/panel/<panel_id><state_path>`` with
    the panel token as bearer, within what is left of *deadline*. ``{}`` for a
    declaration with no state route.

    Raises:
        _AppRefused: ``unreachable`` for any failure to read a JSON object of at
            most :data:`_APP_STATE_MAX_BYTES` bytes in time.
    """
    state_path = entry.get("state_path")
    if not state_path:
        return {}
    panel_id = entry.get("panel_id")
    if not isinstance(panel_id, str) or not isinstance(state_path, str):
        raise _AppRefused("refused", "the declaration names no panel and state route")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", panel_id) or not state_path.startswith("/"):
        raise _AppRefused("refused", "the declaration's panel or state route is malformed")
    port = (os.environ.get(_WEB_PORT_ENV) or "").strip()
    token = (os.environ.get(_PANEL_TOKEN_ENV) or "").strip()
    if not port.isdigit() or not token:
        raise _AppRefused("unreachable", "no web terminal to read the application's state from")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _AppRefused("unreachable", "the prompt's time to read the state is spent")
    import urllib.request

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/panel/{panel_id}{state_path}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=remaining) as resp:
            body = resp.read(_APP_STATE_MAX_BYTES + 1)
    except Exception as exc:
        raise _AppRefused("unreachable", "the application's state could not be read") from exc
    if len(body) > _APP_STATE_MAX_BYTES:
        raise _AppRefused("unreachable", "the application's state is larger than a prompt reads")
    try:
        state = json.loads(body)
    except ValueError as exc:
        raise _AppRefused("unreachable", "the application's state is not JSON") from exc
    if not isinstance(state, dict):
        raise _AppRefused("unreachable", "the application's state is not a JSON object")
    return state


def _approved_field(item) -> str:
    """The ``approved_*`` field a ``bind`` entry names, refusing any other spelling."""
    field = item.get("field") if isinstance(item, dict) else None
    if (
        not isinstance(field, str)
        or not field.startswith(APPROVED_FIELD_PREFIX)
        or field == _APPROVED_TARGET_KEY
    ):
        raise _AppRefused(
            "refused", f"the declaration binds {_prompt_text(field)}, not an approved field"
        )
    return field


def _state_value(state, key: str):
    """The value the ``state_fields`` *key* names in *state*, ``None`` when it names none.

    A dotted key (``step.digest``) is a path through nested mappings; a path
    that crosses a value that is not a mapping names nothing.
    """
    value = state
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _app_binding(entry, tool_input, state, target) -> dict:
    """The approved fields of this call: the target, then every bound entry.

    A ``state_fields`` entry whose key (a dotted path, :func:`_state_value`)
    names nothing in the state is not bound;
    ``require`` decides whether the call may still be asked. Every input digest
    is required: one over a key the input lacks refuses before the prompt, with
    the sentence the application SDK refuses the same call with.

    Raises:
        _AppRefused: ``refused`` for a malformed entry or a digest the input
            cannot produce.
    """
    bind = entry.get("bind") or {}
    if not isinstance(bind, dict):
        raise _AppRefused("refused", "the declaration's bind is not a mapping")
    binding = {_APPROVED_TARGET_KEY: target}
    for item in bind.get("state_fields") or ():
        field = _approved_field(item)
        key = item.get("key")
        if not isinstance(key, str):
            raise _AppRefused("refused", f"{field} names no state key")
        value = _state_value(state, key)
        if value is None:
            continue
        if not isinstance(value, (str, int, float, bool)):
            raise _AppRefused("refused", f"the state's {_prompt_text(key)} is not a single value")
        binding[field] = value
    _bind_input_digests(bind, tool_input, binding)
    return binding


def _bind_input_digests(bind, tool_input, binding) -> None:
    """Add every ``input_digests`` entry of *bind* to *binding*, over *tool_input*.

    Raises:
        _AppRefused: ``refused`` for a malformed entry or a digest the input
            cannot produce.
    """
    for item in bind.get("input_digests") or ():
        field = _approved_field(item)
        over = item.get("over")
        if not isinstance(over, list) or not over or not all(isinstance(k, str) for k in over):
            raise _AppRefused("refused", f"{field} is over no input keys")
        missing = [key for key in over if key not in tool_input]
        if missing:
            keys = ", ".join(f"`{key}`" for key in missing)
            raise _AppRefused(
                "refused", f"`{field}` is bound over {keys}, which the call does not carry"
            )
        try:
            binding[field] = _prompt_render.input_digest(tool_input, over)
        except Exception as exc:
            raise _AppRefused("refused", f"{field} cannot be computed from the input") from exc


def _app_requirement_unmet(entry, binding) -> str | None:
    """What of the declaration's ``require`` the binding leaves unmet, or ``None``.

    Every ``all_of`` field bound, and exactly one field of each ``one_of`` group.
    """
    require = entry.get("require") or {}
    if not isinstance(require, dict):
        return "the declaration's require is not a mapping"
    all_of = require.get("all_of") or []
    groups = require.get("one_of") or []
    if not isinstance(all_of, list) or not isinstance(groups, list):
        return "the declaration's require is malformed"
    missing = [name for name in all_of if name not in binding]
    if missing:
        return f"{', '.join(map(str, missing))} could not be bound"
    for group in groups:
        if not isinstance(group, list) or not group:
            return "the declaration's require is malformed"
        bound = [name for name in group if name in binding]
        if len(bound) != 1:
            return f"exactly one of {', '.join(map(str, group))} must be bound, not {len(bound)}"
    return None


def _app_header(entry, tool_name, target, hook_input, record, position) -> tuple:
    """The header the declaration cannot suppress.

    The machine's words stand in it only where the target line has none for the
    machine, so every ask says once what the write lands on.
    """
    words = _KIND_WORDS[_target_kind(target, hook_input)]
    named = words in _target_line(hook_input, record=record)
    facts = [_APP_WRITES_LINE, f"Write switch: {position}"]
    return _app_names(entry, tool_name), facts if named else [words, *facts]


def _app_names(entry, tool_name) -> list[str]:
    """The names an application's call goes by; beside the application, its tool's own."""
    prefixes = load_hook_config().get("server_prefixes")
    return [
        f"Application: {_sanitize_label(entry.get('app') or '')}",
        f"Tool: {_sanitize_label(short_tool_name(tool_name, prefixes))}",
    ]


def _app_prompt(entry, tool_input, state, cut) -> tuple[str, str | None]:
    """The declaration's text, then the application's display lines, and the warning.

    A list over the renderer's limits is left out whole, and the warning says so;
    without one it is ``None``. The path of each value the renderer cut is added
    to *cut*.
    """
    template = entry.get("prompt")
    if not isinstance(template, str):
        raise _AppRefused("refused", "the declaration has no prompt")
    lines_key = entry.get("display_lines_key")
    lines: list[str] = []
    warning = None
    try:
        rendered = _prompt_render.render_prompt(template, input=tool_input, state=state, cut=cut)
        if lines_key:
            try:
                lines = _prompt_render.render_display_lines(state.get(lines_key))
            except _prompt_render.DisplayLinesNotShown as exc:
                warning = f"LIST NOT SHOWN: {exc}. Decline if you need the list to decide."
    except Exception as exc:
        raise _AppRefused("refused", f"the prompt cannot be rendered: {exc}") from exc
    return "\n".join([rendered, *lines]), warning


#: An application ask's state: the person was shown all of the prompt, or not.
_ASK_COMPLETE = "complete"
_ASK_WARNED = "warned"


def _app_ask(
    hook_input, entry, header, tool_input, state, record, updated_input
) -> tuple[dict, str | None]:
    """The envelope of an application's ask, and its ask state.

    The prompt is the declaration's, over *tool_input* and *state*; the approved
    call runs with *updated_input*. A prompt that cannot be rendered raises
    :class:`_AppRefused`.

    ``warned`` when the display lines are left out, when a value of the prompt, a
    name in the header or the target line is cut, or when the ask is outside the
    web chat and longer than a terminal's dialog shows; else ``complete``.
    ``None`` where OSPREY cannot say that a person is asked: in a dispatch run and
    under a permission mode that is not in :data:`_PROMPTED_PERMISSION_MODES`.
    """
    cut: list[str] = []
    detail, warning = _app_prompt(entry, tool_input, state, cut)
    output = _ask_envelope(header, detail, hook_input, record, updated_input, warning, cut)
    if (
        os.environ.get("OSPREY_DISPATCH_RUN") == "1"
        or hook_input.get("permission_mode") not in _PROMPTED_PERMISSION_MODES
    ):
        return output, None
    text = output["hookSpecificOutput"]["permissionDecisionReason"]
    # A surface that does not name itself counts as a terminal.
    in_chat = (os.environ.get("OSPREY_WEB_UX") or "").strip() == "chat"
    whole = not (cut or warning) and (in_chat or terminal_shows_whole(text))
    return output, _ASK_COMPLETE if whole else _ASK_WARNED


def _app_approval(hook_input, tool_name, short_name, tool_input, config, entry):
    """Decide an application tool's call from its declaration and the switch. Does not return.

    Reached only after the write verdict allowed the call (``main`` defers a
    refused write before this) and the approval section is valid; its policy
    is not read, as for every governed tool. Refuses, with the application's
    guidance, a tool the render does not hand to the switch, a declaration it
    cannot read, and a call whose ``require`` is unmet; otherwise the switch's
    position decides: at ``asked`` the call is put to a person bound to what
    the prompt showed, at ``allowed`` it runs bound and stamped the same way. A
    dispatch job is asked either way, with the dispatch policy as approver,
    except for a tool a job may not run.
    """
    if not isinstance(entry, dict):
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: its approval declaration is malformed. {_APP_FALLBACK_GUIDANCE}",
            "app_declaration_invalid",
        )
    if not is_governed(tool_name):
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: the render does not hand it to the write switch. "
            f"{_app_guidance(entry, 'refused')}",
            "app_not_gated",
        )
    if os.environ.get("OSPREY_DISPATCH_RUN") == "1":
        refusal = _app_job_refusal(config, tool_name, entry)
        if refusal is not None:
            _deny_app_call(
                hook_input,
                tool_name,
                f"{tool_name} is not run in a dispatch job: {refusal}.",
                "app_denied_in_jobs",
            )

    # A write the hook cannot place keeps its prompt, as any governed write does.
    position = _governed_position(config, tool_name, tool_input, hook_input)
    if position != _POSITION_ALLOWED:
        position = _POSITION_ASKED
    try:
        if _prompt_render is None or _target_state is None:
            raise _AppRefused("unreachable", "the approval prompt's helpers are missing")
        state = _app_state(entry, _preview_deadline())
        kept = _bound_input(tool_input, {})
        read_record = _record_reader(hook_input)
        target = _guarded_run_binding(hook_input, read_record)[_APPROVED_TARGET_KEY]
        binding = _app_binding(entry, kept, state, target)
        unmet = _app_requirement_unmet(entry, binding)
        if unmet is not None:
            raise _AppRefused("refused", unmet)
        header = _app_header(entry, tool_name, target, hook_input, read_record(), position)
        bound = _bound_input(kept, binding)
        ask, ask_state = _app_ask(hook_input, entry, header, kept, state, read_record(), bound)
    except _AppRefused as refused:
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: {refused.detail}. {_app_guidance(entry, refused.kind)}",
            f"app_{refused.kind}",
        )
    except Exception:
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: its approval prompt failed. {_app_guidance(entry, 'refused')}",
            "app_refused",
        )

    if position == _POSITION_ALLOWED:
        # Nobody is asked, so the state goes nowhere; a dispatch job is sent the ask.
        _allow_switch(hook_input, tool_name, short_name, read_record(), bound, binding, ask)
    log_hook("approval", hook_input, status="ask", detail=f"position=asked tool={tool_name}")
    _record_ask(hook_input, ask_state)
    _emit_ask(ask, hook_input, binding, position=_POSITION_ASKED, ask_state=ask_state)
    sys.exit(0)


# -- Application confirm tools --------------------------------------------------
#
# A confirm tool acts outside the control system: it opens a request on another
# service, say, and writes no channel. The write switch does not decide it and
# the login's write tier does not refuse it. What holds it is a person: every
# call is put to the person at this terminal, bound to the inputs the prompt
# showed, and a call nobody can be asked about is refused. So a dispatch job
# runs none, and neither does a session whose permission mode shows no prompt.

#: The `hook_config.json` key holding every application confirm tool's declaration.
APP_CONFIRMS_KEY = "app_confirms"

#: What the header says of every confirm call; the declaration cannot suppress it.
_APP_OUTSIDE_LINE = "Acts outside the control system; the write switch does not decide it."

#: Audit reason of a confirm call refused because no person can be asked.
_APP_CONFIRM_UNPROMPTED = "app_confirm_unprompted"


def _app_confirm(hook_input, tool_name, tool_input, entry):
    """Put an application confirm tool's call to a person, or refuse it. Does not return.

    No position, policy or ``approval.enabled`` is read: the answer is always a
    person's. Refused, with the application's guidance, are a declaration this
    hook cannot read, a call in a dispatch job, a call under a permission mode
    in which the harness shows no prompt, and a call whose bound inputs are
    missing. The stamp records the bound fields and ``approver: human``; the
    application's tool server reads it back before it acts.
    """
    if not isinstance(entry, dict):
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: its confirm declaration is malformed. {_APP_FALLBACK_GUIDANCE}",
            "app_declaration_invalid",
        )
    if os.environ.get("OSPREY_DISPATCH_RUN") == "1":
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} is not run in a dispatch job: a person confirms every call of "
            "it, and a job has nobody to ask.",
            "app_denied_in_jobs",
        )
    if hook_input.get("permission_mode") not in _PROMPTED_PERMISSION_MODES:
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: a person confirms every call of it, and this session's "
            "permission mode puts no prompt in front of one.",
            _APP_CONFIRM_UNPROMPTED,
        )
    try:
        if _prompt_render is None:
            raise _AppRefused("unreachable", "the approval prompt's helpers are missing")
        bind = entry.get("bind") or {}
        if not isinstance(bind, dict) or bind.get("state_fields"):
            raise _AppRefused("refused", "the declaration's bind is not a set of input digests")
        kept = _bound_input(tool_input, {})
        binding: dict = {}
        _bind_input_digests(bind, kept, binding)
        header = _app_names(entry, tool_name), [_APP_OUTSIDE_LINE]
        record = _record_reader(hook_input)()
        bound = _bound_input(kept, binding)
        ask, ask_state = _app_ask(hook_input, entry, header, kept, {}, record, bound)
    except _AppRefused as refused:
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: {refused.detail}. {_app_guidance(entry, refused.kind)}",
            f"app_{refused.kind}",
        )
    except Exception:
        _deny_app_call(
            hook_input,
            tool_name,
            f"{tool_name} not run: its confirm prompt failed. {_app_guidance(entry, 'refused')}",
            "app_refused",
        )

    log_hook("approval", hook_input, status="ask", detail=f"confirm tool={tool_name}")
    _record_ask(hook_input, ask_state)
    _emit_ask(ask, hook_input, binding, ask_state=ask_state)
    sys.exit(0)


# -- pyaml_measure ------------------------------------------------------------
#
# A measurement runs on the pyAML view the build recorded in the render. The
# prompt shows the view's path and digest and every stepping argument, and the
# approved call carries the digest; the sandbox script refuses a view whose bytes
# differ from it. The hook describes a measurement from the block the build
# wrote and judges no model or kind: a call the block does not map goes to the
# tool, which refuses it. The names below are the view writer's paths
# (`osprey.facility.views.pyaml`), restated because this hook is deployed
# standalone; tests/hooks/test_approval_hook.py pins them.

#: The view's directory under the render, and each model's configuration in it.
_PYAML_VIEW_ROOT = ("data", "pyaml")
_PYAML_CONFIGURATION_FILE = "configuration.yaml"

#: The stepped role the view's RF plant stands for; its setpoints are the block's ``rf``.
_PYAML_RF = "rf"

#: The request values an omitted argument takes; ``by`` ``group`` steps once
#: from the present setting, so an omitted modulation is unipolar there. Which
#: kinds take ``by`` and whose devices ``correctors`` may name are the
#: measurement block's ``by_kinds`` and ``corrector_roles``, which the build
#: writes from the model's kind block.
_PYAML_DEFAULT_MODULATION = "bipolar"
_PYAML_DEFAULT_BY = "magnet"
_PYAML_GROUP = "group"
_PYAML_GROUP_MODULATION = "unipolar"

#: The tool argument that carries the approved view digest.
_APPROVED_VIEW_KEY = "approved_view_sha256"

#: Audit reason of a measurement refused for its view.
_PYAML_VIEW_AUDIT_REASON = "pyaml_view_refused"


def _pyaml_view_path(hook_input, model) -> tuple[str, str]:
    """``(relative, absolute)`` path of *model*'s pyAML configuration in the render."""
    relative = "/".join((*_PYAML_VIEW_ROOT, str(model), _PYAML_CONFIGURATION_FILE))
    return relative, os.path.join(get_project_dir(hook_input), *relative.split("/"))


def _checked_view(hook_input, tool, model, block) -> tuple[str, str]:
    """``(relative path, digest)`` of *model*'s pyAML view, equal to the build's record.

    Raises:
        _MeasureRefused: The view cannot be read or its bytes differ from the
            digest the build recorded.
    """
    relative, path = _pyaml_view_path(hook_input, model)
    root = os.path.realpath(os.path.join(get_project_dir(hook_input), *_PYAML_VIEW_ROOT))
    recorded = block.get("view_sha256")
    try:
        if os.path.commonpath([os.path.realpath(path), root]) != root:
            raise ValueError(f"{path} is outside {root}")
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
    except (OSError, ValueError):
        raise _MeasureRefused(
            f"{tool}: the pyAML view of {model} cannot be read: {relative}",
            _PYAML_VIEW_AUDIT_REASON,
        ) from None
    if not isinstance(recorded, str) or digest != recorded:
        raise _MeasureRefused(
            f"{tool}: the pyAML view of {model} differs from the one the build "
            f"recorded: {relative}",
            _PYAML_VIEW_AUDIT_REASON,
        )
    return relative, digest


#: The directory of the state directory ``pyaml_correct`` stores correction
#: records in, named by the sha256 of their bytes. Restates
#: ``osprey.mcp_server.python_executor.tools._pyaml_correction.CORRECTIONS_DIR``.
_PYAML_CORRECTIONS_DIR = "pyaml_corrections"

#: Audit reason of a correction refused for its record.
_PYAML_RECORD_AUDIT_REASON = "pyaml_record_refused"

#: A record's name: the sha256 of its bytes, in lowercase hex.
_PYAML_RECORD_NAME = re.compile(r"[0-9a-f]{64}")

#: The rows of a preview record, which ``pyaml_measure_preview`` stores in the
#: same directory: each shared supply a measurement writes, with the setpoint it
#: holds (``before``) and the one the first step's split gives it (``after``).
_PYAML_PREVIEW_ROWS = "shared_supplies"

#: A unit the prompt shows as written: letters, digits and the signs units use.
_PYAML_PLAIN_UNIT = re.compile(r"[A-Za-z0-9/%.^*-]{1,16}")


def _correction_record(hook_input, name, rows="setpoints") -> dict:
    """The record stored under *name*, its bytes hashing to it.

    A correction record, which ``pyaml_correct`` stored and ``pyaml_apply``
    names, lists its ``setpoints``; with *rows* ``shared_supplies``, the preview
    record ``pyaml_measure_preview`` stored and ``pyaml_measure`` names.

    Raises:
        _MeasureRefused: *name* is no record name, or no such record whose
            bytes hash to it is stored.
    """
    preview = rows == _PYAML_PREVIEW_ROWS
    tool, what, source = (
        ("pyaml_measure", "preview", "pyaml_measure_preview")
        if preview
        else ("pyaml_apply", "correction", "pyaml_correct")
    )

    def refused(why):
        return _MeasureRefused(f"{tool}: {why}", _PYAML_RECORD_AUDIT_REASON)

    if not isinstance(name, str) or not _PYAML_RECORD_NAME.fullmatch(name):
        raise refused(f"record {_prompt_text(name)} is not a {what} record's name")
    directory = _approval_state_dir(hook_input)
    if not directory:
        raise refused(f"no state directory holds {what} records")
    try:
        with open(os.path.join(str(directory), _PYAML_CORRECTIONS_DIR, f"{name}.json"), "rb") as f:
            data = f.read()
    except OSError:
        raise refused(f"no {what} record {name} is stored") from None
    if hashlib.sha256(data).hexdigest() != name:
        raise refused(f"{what} record {name} differs from the one {source} stored")
    try:
        record = json.loads(data)
    except ValueError:
        raise refused(f"{what} record {name} is not JSON") from None
    if not isinstance(record, dict) or not isinstance(record.get(rows), list):
        raise refused(f"{what} record {name} is not a {what} record")
    return record


def _preview_rows(tool_input, hook_input, model, kind, digest, written) -> dict:
    """``address -> (before, after, unit)`` of the preview record a measurement names.

    A measurement that writes shared supplies runs only on a preview record:
    the prompt shows the record's numbers, and the run starts only while each
    supply still holds the record's ``before``.

    Raises:
        _MeasureRefused: The call names no record, or one that cannot be read,
            is of another model, kind or view, or does not list exactly the
            shared supplies in *written*.
    """
    name = tool_input.get("record")
    if name is None:
        raise _MeasureRefused(
            f"pyaml_measure: {kind} on {model} writes {len(written)} shared supplies; "
            "run pyaml_measure_preview with the same arguments and pass its record",
            _PYAML_RECORD_AUDIT_REASON,
        )
    record = _correction_record(hook_input, name, _PYAML_PREVIEW_ROWS)
    if record.get("model") != model or record.get("kind") != kind:
        raise _MeasureRefused(
            f"pyaml_measure: preview record {name} is of "
            f"{_prompt_text(record.get('kind'))} on {_prompt_text(record.get('model'))}, "
            f"not {kind} on {model}",
            _PYAML_RECORD_AUDIT_REASON,
        )
    if record.get("view_sha256") != digest:
        raise _MeasureRefused(
            f"pyaml_measure: preview record {name} was computed on another pyAML view of "
            f"{model} than the one the build recorded",
            _PYAML_VIEW_AUDIT_REASON,
        )
    rows = {
        str(row.get("address")): (row.get("before"), row.get("after"), row.get("unit"))
        for row in record[_PYAML_PREVIEW_ROWS]
        if isinstance(row, dict)
    }
    if sorted(rows) != sorted(written):
        raise _MeasureRefused(
            f"pyaml_measure: preview record {name} is of other shared supplies than "
            f"{kind} on {model} writes",
            _PYAML_RECORD_AUDIT_REASON,
        )
    return rows


def _pyaml_measure_lines(tool_input, hook_input) -> tuple[list[str], str] | None:
    """The prompt lines of a measurement and the view digest its call is bound to.

    Returns:
        ``None`` when the block maps no view for the call's model or no
        stepped roles for its kind; the tool refuses such a call.

    Raises:
        _MeasureRefused: The view's bytes differ from the digest the
            build recorded, the call names a corrector that is no device of
            the kind's corrector groups, it steps more setpoints than a
            prompt lists, or it writes shared supplies and names no preview
            record of them.
    """
    measurement = load_hook_config().get("measurement") or {}
    models = sorted(measurement)
    model = tool_input.get("model")
    if model is None and len(models) == 1:
        model = models[0]
    if not isinstance(model, str) or model not in measurement:
        return None
    block = measurement[model] or {}
    kind = tool_input.get("kind")
    stepped = (block.get("kinds") or {}).get(kind) if isinstance(kind, str) else None
    if not isinstance(stepped, dict):
        return None
    relative, digest = _checked_view(hook_input, "pyaml_measure", model, block)
    groups = block.get("groups") or {}
    corrector_roles = (block.get("corrector_roles") or {}).get(kind) or []
    correctors = tool_input.get("correctors")
    owned = block.get("devices") or {}
    if correctors and corrector_roles:
        held = {str(device) for role in corrector_roles for device in owned.get(role) or {}}
        strangers = (
            [str(device) for device in correctors if str(device) not in held]
            if isinstance(correctors, list)
            else [str(correctors)]
        )
        if strangers:
            raise _MeasureRefused(
                f"pyaml_measure: {_prompt_text(strangers[0])} is no corrector device of "
                f"{model}; correctors are device ids",
                _PYAML_VIEW_AUDIT_REASON,
            )
    setpoints: list[str] = []
    for role in sorted(stepped):
        if role == _PYAML_RF:
            rf = [str(address) for address in block.get(_PYAML_RF) or []]
            if not rf:
                raise _MeasureRefused(
                    f"pyaml_measure: {kind} steps the RF frequency and the pyAML view of "
                    f"{model} names no RF setpoint: {relative}",
                    _PYAML_VIEW_AUDIT_REASON,
                )
            setpoints.extend(rf)
        elif correctors and role in corrector_roles:
            members = owned.get(role) or {}
            for device in correctors:
                written = members.get(str(device)) or []
                setpoints.extend(str(a) for a in written if str(a) not in setpoints)
        else:
            setpoints.extend(str(address) for address in groups.get(role) or [])
    if len(setpoints) > _PROMPT_MAX_LISTED:
        raise _MeasureRefused(
            f"pyaml_measure: {kind} on {model} writes {len(setpoints)} setpoints, "
            "more than an approval prompt lists",
            _PYAML_VIEW_AUDIT_REASON,
        )
    by_kinds = block.get("by_kinds") or []
    by = (tool_input.get("by") or _PYAML_DEFAULT_BY) if kind in by_kinds else None
    modulation = tool_input.get("modulation") or (
        _PYAML_GROUP_MODULATION if by == _PYAML_GROUP else _PYAML_DEFAULT_MODULATION
    )
    shared = {str(address) for address in block.get("shared_supplies") or []}
    written = [address for address in setpoints if address in shared]
    resplit = _preview_rows(tool_input, hook_input, model, kind, digest, written) if written else {}
    # What the run writes comes first and the digests last, since a terminal may cut
    # a longer prompt after ten rows. One shared supply fits a prompt it shows whole.
    lines = [f"Model: {model} | Kind: {kind}"]
    if written:
        lines.append(
            "Shared supplies: the first step moves each from the setpoint it holds to "
            "pyAML's split of its magnet's strengths, as shown, and steps from there. "
            "The run writes each back when it completes, stops or fails; a killed run "
            "leaves each where it stopped."
        )
    lines.append(f"Setpoints written: {len(setpoints)}")
    for address in setpoints:
        line = f"  {_prompt_text(address)}"
        if address in resplit:
            before, after, unit = resplit[address]
            shown = ""
            if isinstance(unit, str) and unit:
                # A unit of plain unit characters is shown bare; any other text quoted.
                plain = _PYAML_PLAIN_UNIT.fullmatch(unit)
                shown = f" {unit if plain else _prompt_text(unit)}"
            line += f": {_prompt_text(before)} -> {_prompt_text(after)}{shown} (shared supply)"
        lines.append(line)
    lines.append(f"Modulation: {_prompt_text(modulation)}")
    if by is not None:
        lines.append(f"By: {_prompt_text(by)}")
        if by == _PYAML_GROUP:
            for role, array in sorted(stepped.items()):
                if role == _PYAML_RF:
                    continue
                count = len(groups.get(role) or [])
                lines.append(f"  group {array} steps {count} setpoints as one knob")
    if written:
        lines.append(f"Record: {tool_input.get('record')}")
    lines.append(f"pyAML view: {relative}, sha256 {digest}")
    return lines, digest


def _measure_call(hook_input, tool_name, tool_input, read_record):
    """The prompt lines, rewritten input and binding of a measurement, or a deny.

    A measurement always runs under the target's run lock: its binding is
    ``approved_target`` plus ``approved_view_sha256``, each set over any value
    the agent supplied. ``None`` when the block does not map the call.
    """
    try:
        described = _pyaml_measure_lines(tool_input, hook_input)
    except _MeasureRefused as refusal:
        _deny_measure(hook_input, tool_name, refusal)
    if described is None:
        return None
    lines, digest = described
    binding = {**_guarded_run_binding(hook_input, read_record), _APPROVED_VIEW_KEY: digest}
    return lines, _bound_input(tool_input, binding), binding


def _pyaml_apply_lines(tool_input, hook_input) -> tuple[list[str], str]:
    """The prompt lines of a correction and the view digest its call is bound to.

    Raises:
        _MeasureRefused: The record cannot be read, names a model the block does
            not map, was computed on another view than the build's, or writes
            more setpoints than a prompt lists.
    """
    name = tool_input.get("record")
    record = _correction_record(hook_input, name)
    model = record.get("model")
    block = (
        (load_hook_config().get("measurement") or {}).get(model) if isinstance(model, str) else None
    )
    if not isinstance(block, dict):
        raise _MeasureRefused(
            f"pyaml_apply: correction record {name} names model {_prompt_text(model)}, "
            "which has no pyAML view",
            _PYAML_RECORD_AUDIT_REASON,
        )
    relative, digest = _checked_view(hook_input, "pyaml_apply", model, block)
    if record.get("view_sha256") != digest:
        raise _MeasureRefused(
            f"pyaml_apply: correction record {name} was computed on another pyAML view of "
            f"{model} than the one the build recorded",
            _PYAML_VIEW_AUDIT_REASON,
        )
    rows = [row for row in record["setpoints"] if isinstance(row, dict)]
    if len(rows) != len(record["setpoints"]) or not rows:
        raise _MeasureRefused(
            f"pyaml_apply: correction record {name} is not a correction record",
            _PYAML_RECORD_AUDIT_REASON,
        )
    if len(rows) > _PROMPT_MAX_LISTED:
        raise _MeasureRefused(
            f"pyaml_apply: correction record {name} writes {len(rows)} setpoints, "
            "more than an approval prompt lists",
            _PYAML_RECORD_AUDIT_REASON,
        )

    def pair(key):
        return _prompt_text(record.get(key))

    # The order of a measurement's lines, on few enough rows that a terminal shows a
    # correction of one setpoint whole.
    lines = [
        f"Model: {model} | Correction: {_prompt_text(record.get('tool'))}",
        f"Setpoints written: {len(rows)}",
    ]
    lines.extend(
        f"  {_prompt_text(row.get('address'))}: "
        f"{_prompt_text(row.get('before'))} -> {_prompt_text(row.get('after'))}"
        for row in rows
    )
    lines += [
        f"Present: {pair('present')} ({_prompt_text(record.get('present_from'))})",
        f"Target: {pair('target')}",
        f"Predicted: {pair('predicted')}",
        f"Record: {name}",
        f"pyAML view: {relative}, sha256 {digest}",
    ]
    return lines, digest


def _apply_call(hook_input, tool_name, tool_input, read_record):
    """The prompt lines, rewritten input and binding of a correction, or a deny.

    A correction always runs under the target's run lock: its binding is
    ``approved_target`` plus ``approved_view_sha256``, each set over any value
    the agent supplied.
    """
    try:
        lines, digest = _pyaml_apply_lines(tool_input, hook_input)
    except _MeasureRefused as refusal:
        _deny_measure(hook_input, tool_name, refusal)
    binding = {**_guarded_run_binding(hook_input, read_record), _APPROVED_VIEW_KEY: digest}
    return lines, _bound_input(tool_input, binding), binding


def _bind_call(hook_input, tool_name, tool_input, read_record):
    """What approving this call rewrites, the same whichever position approves it.

    Returns ``(measure lines, updated input, binding)``, the last two ``None`` for
    a call with nothing to bind, or ``None`` for a measurement the block does not
    map. A measurement refused here is denied and does not return: a list too long
    to show is too long to run unseen.
    """
    builtin = builtin_tool_name(tool_name)
    if builtin in ("execute", "execute_file"):
        updated_input, binding = _guarded_call(hook_input, tool_input, read_record)
        return [], updated_input, binding
    if builtin == "pyaml_measure":
        return _measure_call(hook_input, tool_name, tool_input, read_record)
    if builtin == "pyaml_apply":
        return _apply_call(hook_input, tool_name, tool_input, read_record)
    return [], None, None


def _allow_unmapped_measure(hook_input):
    """Pass on a measurement the block does not map; the tool refuses it. Does not return."""
    log_hook("approval", hook_input, status="allow", detail="pyaml_measure_unmapped")
    json.dump(build_allow_output(), sys.stdout)
    sys.exit(0)


def _describe_ask(hook_input, tool_name, short_name, tool_input, config, read_record):
    """The prompt lines, rewritten input, binding, review id and review stamp of an ask.

    Whatever a describer learns about the recorded control target comes from
    *read_record*, so one prompt describes one read. A run's code is reviewed here,
    so every ask carries the verdict, and a block exits with the deny. The
    framework's describers answer for the framework's tools alone
    (:func:`builtin_tool_name`); *short_name* only names the tool.
    """
    builtin = builtin_tool_name(tool_name)
    bound = _bind_call(hook_input, tool_name, tool_input, read_record)
    if bound is None:
        _allow_unmapped_measure(hook_input)
    lines, updated_input, binding = bound
    lines = list(lines)
    review_id = None
    review_lines, review_stamp, review_text = _review_before_ask(
        hook_input, tool_name, short_name, tool_input
    )
    lines.extend(review_lines)
    if builtin == "execute":
        code = tool_input.get("code")
        exec_mode = tool_input.get("execution_mode", "")
        if isinstance(code, str) and code.strip():
            gallery_link, review_id = _create_pre_execution_notebook(
                code,
                exec_mode,
                config,
                review_text,
                hook_input.get("tool_use_id"),
                hook_input.get("session_id"),
            )
            if gallery_link:
                lines.append(f"Approval preview: {gallery_link}")
    elif builtin == "channel_write":
        channel_list = _channel_write_summary(tool_input)
        if channel_list:
            lines.append(f"Channels: {channel_list}")
    else:
        for describers in (_QUEUE_DESCRIBERS, _TARGET_DESCRIBERS, _CALL_DESCRIBERS):
            if builtin in describers:
                with contextlib.suppress(Exception):
                    lines.extend(describers[builtin](tool_input, config, hook_input, read_record))
                break
    return lines, updated_input, binding, review_id, review_stamp


def _ask_governed(hook_input, tool_name, short_name, tool_input, config, *, store_naming):
    """Put a governed call to a person, whatever the approval policy says. Does not return."""
    read_record = _record_reader(hook_input)
    header = [f"Tool: {short_name}"], [f"Write switch: {_POSITION_ASKED}"]
    reason_parts = []
    if builtin_tool_name(tool_name) == "execute":
        code = tool_input.get("code")
        reason_parts.append(
            "Python execution (mode: "
            f"{_sanitize_label(tool_input.get('execution_mode') or 'unspecified')})"
        )
        if isinstance(code, str) and has_write_patterns(code, config):
            reason_parts.append("Code contains control system write patterns.")
        if store_naming:
            reason_parts.append("Code names the posture store.")
    lines, updated_input, binding, review_id, review_stamp = _describe_ask(
        hook_input, tool_name, short_name, tool_input, config, read_record
    )
    reason_parts.extend(lines)
    log_hook("approval", hook_input, status="ask", detail=f"position=asked tool={short_name}")
    _emit_ask(
        build_approval_output(
            "\n".join(reason_parts), hook_input, read_record, updated_input, header
        ),
        hook_input,
        binding,
        review_id=review_id,
        position=_POSITION_ASKED,
        review=review_stamp,
    )
    sys.exit(0)


def _allow_governed(hook_input, tool_name, short_name, tool_input):
    """Run a governed call at ``allowed``, with the records an ask leaves. Does not return.

    The server reads the same stamps either way, so the prelude is the ask's: one
    read of the record, the binding, the window stamp. A start shows no queue, so
    it withdraws any token an earlier prompt stamped. In a dispatch run the
    envelope is an ask, because only that carries ``updatedInput`` past the
    worker's backstop.
    """
    read_record = _record_reader(hook_input)
    bound = _bind_call(hook_input, tool_name, tool_input, read_record)
    if bound is None:
        _allow_unmapped_measure(hook_input)
    _lines, updated_input, binding = bound
    _allow_switch(hook_input, tool_name, short_name, read_record(), updated_input, binding)


def _allow_switch(hook_input, tool_name, short_name, record, updated_input, binding, ask=None):
    """Run a call the switch approved, with the records an ask leaves. Does not return.

    *ask* is the envelope a dispatch run is sent, an application's with its prompt;
    left unset, it names the tool and the position.
    """
    _stamp_write_approval(hook_input, record)
    if builtin_tool_name(tool_name) == _LANE_ADDRESSED_TOOL:
        _null_queue_start_stamps(hook_input)
    approver = _stamp_approver(_POSITION_ALLOWED)
    # the audit trail must never cost the call
    with contextlib.suppress(Exception):
        emit_audit(
            "approval",
            hook_input,
            decision=AUDIT_DECISION_APPROVED,
            subject=tool_name,
            reason="switch",
            detail=f"approver={approver} position={_POSITION_ALLOWED}",
        )
    _stamp_ask(hook_input, approved=binding, position=_POSITION_ALLOWED)
    log_hook("approval", hook_input, status="allow", detail=f"position=allowed tool={short_name}")
    if os.environ.get("OSPREY_DISPATCH_RUN") == "1":
        header = [f"Tool: {short_name}"], [f"Write switch: {_POSITION_ALLOWED}"]
        output = ask or _ask_envelope(header, "", hook_input, record, updated_input)
    else:
        output = build_allow_output()
        if updated_input is not None:
            output["hookSpecificOutput"]["updatedInput"] = dict(updated_input)
    json.dump(output, sys.stdout)
    sys.exit(0)


def _governed_main(config, tool_name, short_name, tool_input, hook_input):
    """Decide a governed call from the switch's position. Does not return.

    A write the verdict refuses has already deferred.
    """
    builtin = builtin_tool_name(tool_name)
    if builtin in _STORE_PATH_TOOLS and _names_store(tool_input.get("code")):
        if os.environ.get("OSPREY_DISPATCH_RUN") == "1":
            _deny_store_path(hook_input, tool_name)
        _ask_governed(hook_input, tool_name, short_name, tool_input, config, store_naming=True)
    if builtin in ("execute", "execute_file"):
        # `execute_file` carries a path, so it has no code to read here.
        code = tool_input.get("code")
        read_only = tool_input.get("execution_mode", "readonly") == "readonly" and not (
            isinstance(code, str) and has_write_patterns(code, config)
        )
    else:
        read_only = not is_write_call(tool_name, tool_input)
    if read_only:
        log_hook("approval", hook_input, status="allow", detail=f"read_only tool={short_name}")
        json.dump(build_allow_output(), sys.stdout)
        sys.exit(0)
    position = _governed_position(config, tool_name, tool_input, hook_input)
    if position == _POSITION_ALLOWED:
        _allow_governed(hook_input, tool_name, short_name, tool_input)
    _ask_governed(hook_input, tool_name, short_name, tool_input, config, store_naming=False)


def main():
    # What the harness will allow this hook, straight from the rendered
    # command. The render derives the `--budget` value and the harness timeout
    # from one number, so the pre-flight can spend the time it actually has
    # instead of a constant that may outlive the process holding it.
    global _PREVIEW_BUDGET_S
    _PREVIEW_BUDGET_S = _preview_budget(_parse_hook_budget(sys.argv[1:]))

    hook_input = get_hook_input()
    if not hook_input:
        sys.exit(0)

    # The outcome branches: an asked call ran, or the turn ended. Neither makes a
    # decision. A call a person approved gets the approval as context the model
    # reads, because the prompt it was approved at is not visible to the model.
    event = hook_input.get("hook_event_name")
    if event in ("PostToolUse", "PostToolUseFailure"):
        note = _record_executed(hook_input)
        if note is not None:
            _emit_outcome_note(event, note)
        sys.exit(0)
    if event in ("Stop", "StopFailure"):
        _close_unanswered_asks(hook_input)
        sys.exit(0)

    tool_name = hook_input.get("tool_name", "")

    # Only inspect OSPREY tools (prefixes loaded from hook_config.json)
    _prefixes = load_hook_config().get("approval_prefixes", [])
    matched_prefix = None
    for prefix in _prefixes:
        if tool_name.startswith(prefix):
            matched_prefix = prefix
            break
    if matched_prefix is None:
        sys.exit(0)

    tool_input = hook_input.get("tool_input", {})
    # `short_name` names the tool in prompts and logs and keys `approval.tools`;
    # `builtin` is what dispatch reads. Only a framework server's tool has one,
    # so an application or facility tool spelled like a framework tool is never
    # handled as it.
    short_name = short_tool_name(tool_name, _prefixes)
    builtin = builtin_tool_name(tool_name)

    # Plan mode: the plan-mode rule denies this call, and an ask here would win over its deny.
    if _plan_mode is not None and _plan_mode.plan_mode_denies(hook_input):
        log_hook("approval", hook_input, status="defer", detail=f"plan_mode tool={short_name}")
        sys.exit(0)

    # An application confirm tool acts outside the control system, so nothing
    # below decides it: not the write posture, not the approval section, not
    # the switch. Its declaration puts every call to a person.
    app_confirms = load_hook_config().get(APP_CONFIRMS_KEY)
    if isinstance(app_confirms, dict) and tool_name in app_confirms:
        _app_confirm(hook_input, tool_name, tool_input, app_confirms[tool_name])

    config = load_osprey_config(hook_input)
    approval_config = config.get("approval", {})

    # Deterministic short-circuit when this deployment is NOT armed for the
    # target this call would act on. On the pinned Claude Code, writes_check's
    # deny holds even when this hook also asks: scenario (b) of
    # tests/e2e/claude_code/test_chat_approval_gates_scripted.py shows no card and
    # no run. The defer still means this hook raises no ask for a call the
    # deployment refuses, so the refusal never depends on how the CLI combines the
    # two decisions.
    #
    # How much this defer carries depends on the render, and posture is per
    # target, so `osprey.cli.templates.claude_code` renders three ways:
    #
    # * NO target may write — every write tool is hard-denied in
    #   `permissions.deny`, which the permission layer refuses. There
    #   the deny is primary and this defer is belt-and-braces against renderer
    #   drift, such as a stale `settings.json` after a posture flip without
    #   regen;
    # * EVERY target may write — nothing is rendered and nothing defers here;
    # * the targets DISAGREE — settings.json is rendered once, before any
    #   session picks a target, so a static deny would be wrong on the armed
    #   target and a static `ask` would be wrong on the unarmed one. The render
    #   therefore steps aside entirely: it denies nothing and pulls every
    #   writes-check-gated matcher OUT of `ask`. On that render there is no
    #   static gate at all, and this defer together with writes_check's
    #   per-target deny IS the whole gate — for the lane-addressed queue tools
    #   writes_check skips, the bluesky tools' own lane-bound posture re-read is.
    #
    # Three-way: `True` prompts as usual, `False` defers, and `None` (a call
    # that is not a write, or a start whose lane cannot be placed) keeps normal
    # approval. A target with no stated write tier has the tier `never`, so its
    # writes answer `False` and defer; silence is never an allow. Only `False`
    # defers, and only where a refusal is guaranteed — see
    # `_call_write_posture`, which answers every part of that question.
    if _call_write_posture(config, tool_name, tool_input, hook_input) is False:
        log_hook(
            "approval",
            hook_input,
            status="defer",
            detail=f"writes_not_armed tool={short_name}",
        )
        sys.exit(0)

    # A readwrite `execute` whose code spells a direct client-library write is
    # refused here, before any human is asked: the runtime block would refuse
    # it anyway. Placed ahead of the `enabled` and `skip` checks so neither
    # turns a certain refusal into a silent allow. `execute_file` carries a
    # path, not code, so it keeps its ask and relies on the runtime block.
    if builtin == "execute" and tool_input.get("execution_mode") == "readwrite":
        spelling = _raw_client_write_spelling(tool_input.get("code"))
        if spelling is not None:
            _deny_raw_client_write(hook_input, tool_name, spelling)

    # The switch is read only as a bool: a section that is not a mapping, or a
    # stated switch that is not true or false, allows nothing and asks nobody.
    if not isinstance(approval_config, dict):
        _deny_approval_config_invalid(
            hook_input, tool_name, _APPROVAL_SECTION_INVALID_REASON.format(value=approval_config)
        )
    if "enabled" in approval_config and not isinstance(approval_config["enabled"], bool):
        _deny_approval_config_invalid(
            hook_input,
            tool_name,
            _APPROVAL_CONFIG_INVALID_REASON.format(value=approval_config["enabled"]),
        )

    # An application tool is governed by construction (its server declares it
    # in `writes:`) and its declaration describes the call; the switch's
    # position decides for it and for every other governed tool, and the
    # policy below is not read for one.
    app_approvals = load_hook_config().get(APP_APPROVALS_KEY)
    if isinstance(app_approvals, dict) and tool_name in app_approvals:
        _app_approval(
            hook_input, tool_name, short_name, tool_input, config, app_approvals[tool_name]
        )
    if is_governed(tool_name):
        _governed_main(config, tool_name, short_name, tool_input, hook_input)

    # Executor code that names the posture store runs only on a person's
    # approval. Placed ahead of the `enabled` and `skip` allows and the
    # selective-readonly allow, so none of them lets it through. A dispatch run
    # has no person to ask, and a call whose policy asks nobody cannot be
    # approved: both are denied. Where the policy asks, the call is forced into
    # the ordinary ask below, whose stamp the executor reads back before it
    # spawns. `execute_file` carries a path; the executor checks the file.
    store_naming = builtin in _STORE_PATH_TOOLS and _names_store(tool_input.get("code"))
    if store_naming:
        store_policy = approval_config.get("tools", {}).get(
            short_name, approval_config.get("default_policy", "always")
        )
        if (
            os.environ.get("OSPREY_DISPATCH_RUN") == "1"
            or approval_config.get("enabled", True) is False
            or store_policy == "skip"
        ):
            _deny_store_path(hook_input, tool_name)

    # Global toggle — false means allow everything
    if approval_config.get("enabled", True) is False:
        log_hook("approval", hook_input, status="allow", detail="enabled=false")
        json.dump(build_allow_output(), sys.stdout)
        sys.exit(0)

    # Per-tool policy dispatch (default_policy applies when `tools` is absent
    # or the specific tool isn't listed; production default is "always").
    default_policy = approval_config.get("default_policy", "always")
    tool_policies = approval_config.get("tools", {})
    policy = tool_policies.get(short_name, default_policy)

    # Refuse policy — the action never runs for this login, asked or not
    if policy == _REFUSE_POLICY:
        _deny_refused_policy(hook_input, tool_name)

    # A session-approvable tool with no stated policy: in the `default` mode the
    # permission flow asks, and a session allow rule the operator added answers
    # the calls after it. An ask from here would outrank that rule, so this hook
    # raises none. `default` alone, not every mode in which a hook's ask reaches a
    # person: in `auto` the CLI's classifier would answer the call this hook left,
    # and no person would be asked. There and in every other mode the ordinary
    # policy below decides.
    if (
        short_name not in tool_policies
        and policy == "always"
        and hook_input.get("permission_mode") == "default"
        and _is_session_ask_tool(tool_name)
    ):
        log_hook("approval", hook_input, status="defer", detail=f"session_ask tool={short_name}")
        sys.exit(0)

    # Skip policy — no approval needed
    if policy == "skip":
        log_hook("approval", hook_input, status="allow", detail=f"policy=skip tool={short_name}")
        json.dump(build_allow_output(), sys.stdout)
        sys.exit(0)

    header = [f"Tool: {short_name}"], [f"Approval policy: {policy}"]

    # Selective policy — content-aware analysis
    if policy == "selective":
        if builtin == "execute":
            exec_mode = tool_input.get("execution_mode", "")
            code = tool_input.get("code", "")

            writes_detected = has_write_patterns(code, config)
            # The agent asking for write mode is itself the signal: approval must not
            # rest on the regex recognising the spelling of the write.
            needs_approval = exec_mode == "readwrite" or writes_detected or store_naming
            if needs_approval:
                read_record = _record_reader(hook_input)
                updated_input, binding = _guarded_call(hook_input, tool_input, read_record)
                reason_parts = [
                    f"Python execution (mode: {_sanitize_label(exec_mode or 'unspecified')})"
                ]
                if writes_detected:
                    reason_parts.append("Code contains control system write patterns.")
                if store_naming:
                    reason_parts.append("Code names the posture store.")
                review_lines, review_stamp, review_text = _review_before_ask(
                    hook_input, tool_name, short_name, tool_input
                )
                reason_parts.extend(review_lines)
                review_id = None
                if code.strip():
                    gallery_link, review_id = _create_pre_execution_notebook(
                        code,
                        exec_mode,
                        config,
                        review_text,
                        hook_input.get("tool_use_id"),
                        hook_input.get("session_id"),
                    )
                    if gallery_link:
                        reason_parts.append(f"Approval preview: {gallery_link}")
                reason = "\n".join(reason_parts)
                log_hook("approval", hook_input, status="ask", detail="execute_selective")
                _emit_ask(
                    build_approval_output(reason, hook_input, read_record, updated_input, header),
                    hook_input,
                    binding,
                    review_id=review_id,
                    review=review_stamp,
                )
                sys.exit(0)

            # Selective execute without write indicators — allow
            log_hook("approval", hook_input, status="allow", detail="execute_selective_readonly")
            json.dump(build_allow_output(), sys.stdout)
            sys.exit(0)

        # For channel_write under selective, treat as always (conservative)
        if builtin == "channel_write":
            channel_list = _channel_write_summary(tool_input)
            reason = f"Channel write: {channel_list or 'unknown'}"
            log_hook("approval", hook_input, status="ask", detail="channel_write_selective")
            _emit_ask(build_approval_output(reason, hook_input, header=header), hook_input)
            sys.exit(0)

        # Other tools under selective: treat as always (conservative)
        # Falls through to "always" handling below

    # Always policy (explicit or fallback from selective for non-execute/write tools)
    # One reader for this whole prompt: whatever a describer learns about the
    # recorded control target, the `Target:` line and the write-approval stamp below are
    # rendered from the same read. It resolves nothing until something asks, so a
    # prompt with no target-aware describer costs exactly what it always did.
    read_record = _record_reader(hook_input)
    lines, updated_input, binding, review_id, review_stamp = _describe_ask(
        hook_input, tool_name, short_name, tool_input, config, read_record
    )
    log_hook(
        "approval",
        hook_input,
        status="ask",
        detail=f"policy={policy} tool={short_name}",
    )
    _emit_ask(
        build_approval_output("\n".join(lines), hook_input, read_record, updated_input, header),
        hook_input,
        binding,
        review_id=review_id,
        review=review_stamp,
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
