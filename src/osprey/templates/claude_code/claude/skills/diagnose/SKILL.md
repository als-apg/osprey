---
name: diagnose
description: >
  What an OSPREY tool error asks of you, and how to investigate a tool, agent
  or MCP server failure. Use when a tool call returned an error, a subagent
  failed, or the MCP infrastructure is not responding: the error classes and
  the reply each needs, when to escalate, the session log, and a structured
  incident report. NOT for diagnosing accelerator or machine operational
  issues.
summary: Error classes, escalation, the session log and OSPREY failure investigation
---

# Diagnose — OSPREY Tool Errors and Failure Investigation

The always-on Error-Handling Protocol says what every error asks: report it,
never fix or work around it. This skill adds what each kind of error needs in
the reply, when to escalate, and, for a failure that needs more than a reply,
an investigation that ends in a structured incident report for developer
handoff.

## Error Classes

| Class | Examples | Your Response |
|-------|----------|---------------|
| **Connection** | A service OSPREY talks to did not answer or would not serve the request: the Bluesky or Phoebus bridge, the artifact gallery, the web terminal, the logbook search database, the graph store, the agent record, the `python_executor` sandbox, the control system | Name **which** service, from the error's `error_type`, message and `details` (`details.subsystem`, `details.active_target`). Say "control system" only when the envelope names it — `connection_error` / `timeout_error` from the controls server, or a `details.active_target`. A `channel_unreachable` names the channel (`details.channel`) and states, as measured when the channel failed, whether the active target answers (`details.target_reachability`): report both as the envelope states them. Suggest the operator check that service or device. |
| **Permission** | Writes disabled, approval denied, channel not writable | Explain the restriction. Do NOT retry or suggest workarounds. |
| **Validation** | Limits violation, invalid channel name, bad parameter | Show the specific violation. Explain what the valid range or format is, if the error says. |
| **Data** | Channel not found, archiver has no data for range, empty results | Report what was searched and that no data was found. Suggest refining the query. |
| **Unanswered** | Every item asked for was tried and none answered (`nothing_answered`) | Name each entry of `details.missing` and its text to the operator. Do not retry the same request. |
| **Execution** | Python code error, runtime exception in execute | Show the traceback. Help the user fix *their* code (not OSPREY's). |
| **Safety** | Sandbox safety limit tripped (resource cap, write-mode guard), python_executor refused to run | Explain which guard tripped. Help the user understand the constraint. Suggest code that respects the limit. Do NOT modify safety configuration. |
| **Internal** | Unexpected server error, missing configuration or dependency, malformed response, an error a bridge or gallery answered with | Report the error verbatim, naming the service the envelope names. Suggest the operator check that service's logs. |

## Replying to an Error

1. **State what you tried** — which tool, with what parameters
2. **Show the error** — the relevant error message (not the full raw JSON unless asked)
3. **Classify it** — by the table above
4. **Give actionable next steps** — by class:
   - Connection/Internal → "The [service the envelope names] appears to be unavailable. An operator may need to check it." Never default to "the control system": an unreachable bridge, gallery or search database is not a control-system fault.
   - Permission → "This operation is currently restricted. [Explain why from the error message.]"
   - Validation → "The value/parameter is outside the allowed range. [Show constraints if available.]"
   - Data → "No results found for [query]. You could try [alternative search terms/time range]."
   - Unanswered → "None of the [items] answered: [each entry of `details.missing` and its text]."
   - Execution → "The code raised an error. Here's what went wrong: [explain]. Here's a fix: [suggest]."
   - Safety → "The execution sandbox refused this code because [explain guard]. To proceed, [rewrite suggestion respecting the constraint]."

## Escalation

Some errors need a human operator's attention:

- **Control system unreachable** (a `connection_error` / `timeout_error` from the controls
  server, or an envelope with `details.active_target`) → The facility's control system
  infrastructure may be down. Suggest checking with the control room or operations staff.
- **One channel unreachable** (`channel_unreachable`) → The envelope measured the active
  target when the channel failed and states the result (`details.target_reachability`).
  Report that statement as it stands: `down` — the target is not answering (escalate as
  above); `reached` — the target answers and only this channel is silent, so name the
  channel; `unmeasured` — say the channel did not answer and that the target's state is
  unmeasured. Do not read further channels to decide it.
  When the envelope also states that the channel directory does not list the name
  (`details.channel_directory`), the name is probably not a channel: use one of the listed
  names it offers if one is the channel meant, otherwise look the channel up, before
  reporting the channel as silent.
- **Any other service unreachable** (a bridge, the gallery, a search or graph store) → Name
  that service. Suggest the operator check it; it is not a control-room matter.
- **Repeated write failures** → Hardware may be in a fault state or in local control mode.
  Suggest checking the device directly.
- **Archiver returning no data for known channels** → The archiver service may need attention.
  Suggest checking the archiver service status.
- **Authentication/authorization errors** → Credentials or permissions may need updating.
  Suggest contacting the system administrator.

---

# Investigating a Failure

When a subagent returns unexpected results, a multi-step workflow partially
fails, or the user asks why something went wrong, systematically investigate,
gather evidence from all available sources, and produce a structured incident
report.

Follow these three phases in order. Do not skip phases.

---

## Phase 1 — Scope

Determine the investigation target. Use `$ARGUMENTS` if provided, otherwise infer from conversation history.

Establish:
- **What failed** — which tool, agent, or workflow produced unexpected results
- **When** — approximate time or position in the conversation
- **Expected vs actual** — what should have happened vs what did happen

Do NOT ask the user questions in this phase. Use conversation context to fill in the scope. If the scope is ambiguous, state your best understanding and proceed — the report will make any ambiguity visible.

---

## Phase 2 — Investigate

Gather evidence from ALL sources below. **Never stop after one source.** Empty results from one source are findings, not dead ends.

### 2a. Conversation Evidence

Review the conversation history for:
- Tool calls that returned errors or unexpected results
- Error envelopes (`error_code`, `error_class`, `message` fields)
- Sequences of calls that suggest a pattern (e.g., repeated retries, cascading failures)
- Subagent delegations and their outcomes

Record each piece of evidence with its source (e.g., "conversation turn N" or "tool call to X").

### 2b. Session Log

Query the session log in this order:

1. **Agent overview**: `session_log(list_agents=True)` — get the full picture of all agents and their tool/error counts
2. **Targeted queries** based on what the overview reveals:
   - If a specific agent had errors: `session_log(agent_id="<id>")`
   - If errors are suspected: `session_log(errors_only=True, last_n=20)`
   - If timing matters: `session_log(since="<timestamp>")`

The session log is a diagnostic tool: read it after a failure, not routinely.

**If session_log returns empty results**, this IS evidence. Record it as a finding and note the possible causes:
- No MCP tool calls were made (only built-in tools like Read/Write/Bash were used)
- The transcript hasn't been written yet (session still in progress, no flush)
- The agent used only non-MCP tools that don't appear in the session log
- The MCP server wasn't connected or wasn't running

Do NOT treat empty session_log results as "nothing to see." Document what was queried, that it was empty, and what that absence implies.

### 2c. Workspace State

1. Call `artifact_list(scope="all")` to see stored artifacts across sessions
2. Call `artifact_read(artifact_id)` on each artifact the report cites

Cross-reference against session_log findings:
- Are there artifacts that should exist but don't? (tool succeeded but nothing saved)
- Are there artifacts from an unexpected tool?
- Does the artifact count match expected outputs?

### 2d. Graph Store (when configured)

If the failure involves the facility-knowledge-graph agent or the `graph` /
`channel-finder` (graph mode) tools: their error envelopes are self-describing —
*unreachable*, *authentication failed*, *empty*, and *timed out* each name their
own remedy, so quote the envelope rather than re-deriving the diagnosis. An
empty result with no error is different evidence: either the store holds no
corpus, or the query named a label or property that does not exist (zero rows,
never an error). Note which of the two the transcript supports. `osprey health`
probes the same store from outside (graphdb category: bolt reachability,
resource count) — cite it when the user has run it.

### 2e. Simulator Models (when the session reads a simulated machine)

If the failure involves channels served by a simulator — the `va` target, the
`standin` target (the live stand-in) or the in-process mock — and readings came
back NaN or INVALID, check each served physics model:

1. **Status addresses** — `Read` `data/simulator/addresses.json`. Its `status`
   list holds one address per served physics model, `<code>:SIM:<model>:STATUS`.
2. **Status values** — read those addresses with `channel_read` (the `controls`
   server's tool, `mcp__controls__channel_read`). A value of `ok` means the
   model's engine serves it; any other value is the engine's own error text.
3. **Model log** — `Read` each model's log, one JSON record per line
   (`instance`, `pid`, `model`, `event`, ...). The logs sit under the
   deployment root's `var/simulator/`: on a host this session runs in `build/`,
   so prefix the paths below with `../`; in a container the project directory
   holds `var/` itself, so read them as written.
   - the `standin` target: `var/simulator/standin/<model>.log`
   - the `va` target and the in-process mock: `var/simulator/<model>.log`,
     keeping only records whose `instance` is `virtual_accelerator` or
     `in_process` (records with instance `live_standin` belong to the stand-in)

State a model's failure reason only from its status value, quoted verbatim. A
log record, or a `<model> (log, instance <i>, pid <p>): ...` line, is context
(when, which process), never the reason. A status of `ok` means the model did
not fail. A status channel that cannot be read is a gap for What Was NOT Found,
never a reason to infer one from the log.

The operator's terminal equivalent is `osprey sim status` (add `--target va` or
`--target standin` for another target): it prints each model's status and a
`log:` line naming each model's log. This session cannot run it; name it in
the Suggested Next Steps when a model status is not `ok` or not readable.

### 2f. Direct Evidence

Extract concrete details from conversation-visible tool responses:
- Exact error messages and error codes
- Parameter values that were passed to failing tools
- Response payloads that were malformed or unexpected
- Timing information (if timestamps are visible in responses)

---

## Phase 3 — Report

Produce a structured incident report as a **self-contained HTML artifact** and save it to the gallery.

### 3a. Generate the HTML report

Build a single HTML string with inline CSS (no external dependencies). Use this structure:

```html
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Diagnostic Report</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family:-apple-system,system-ui,sans-serif; background:#0f172a; color:#e2e8f0; padding:24px; line-height:1.5; }
  .header { border-bottom:2px solid #ef4444; padding-bottom:12px; margin-bottom:24px; }
  .header h1 { font-size:1.4rem; color:#f8fafc; }
  .header .timestamp { font-size:0.85rem; color:#94a3b8; margin-top:4px; }
  .severity { display:inline-block; padding:2px 10px; border-radius:4px; font-weight:600; font-size:0.8rem; text-transform:uppercase; }
  .severity-critical { background:#991b1b; color:#fecaca; }
  .severity-warning  { background:#92400e; color:#fde68a; }
  .severity-info     { background:#1e3a5f; color:#93c5fd; }
  section { margin-bottom:24px; }
  section h2 { font-size:1.1rem; color:#f8fafc; border-bottom:1px solid #334155; padding-bottom:6px; margin-bottom:12px; }
  .evidence-item { background:#1e293b; border-radius:6px; padding:12px; margin-bottom:8px; border-left:3px solid #3b82f6; }
  .evidence-source { font-size:0.75rem; color:#60a5fa; text-transform:uppercase; letter-spacing:0.05em; }
  .evidence-finding { margin-top:4px; }
  .evidence-significance { margin-top:4px; font-size:0.85rem; color:#94a3b8; font-style:italic; }
  .cause-item { background:#1e293b; border-radius:6px; padding:12px; margin-bottom:8px; }
  .cause-rank { display:inline-block; width:24px; height:24px; border-radius:50%; background:#3b82f6; color:#fff; text-align:center; line-height:24px; font-size:0.8rem; font-weight:600; margin-right:8px; }
  .gap-item { background:#1e293b; border-radius:6px; padding:10px; margin-bottom:6px; border-left:3px solid #f59e0b; }
  .next-step { background:#1e293b; border-radius:6px; padding:10px; margin-bottom:6px; border-left:3px solid #22c55e; }
  .timeline-event { display:flex; gap:12px; margin-bottom:8px; }
  .timeline-time { flex:0 0 100px; font-size:0.8rem; color:#60a5fa; text-align:right; padding-top:2px; }
  .timeline-dot { flex:0 0 12px; position:relative; }
  .timeline-dot::before { content:''; display:block; width:10px; height:10px; border-radius:50%; background:#3b82f6; margin-top:5px; }
  .timeline-dot::after { content:''; position:absolute; top:18px; left:4px; width:2px; height:calc(100% + 4px); background:#334155; }
  .timeline-event:last-child .timeline-dot::after { display:none; }
  .timeline-desc { flex:1; }
</style></head><body>
<!-- Fill in sections dynamically based on investigation findings -->
</body></html>
```

Populate the HTML with:

1. **Header** — report title, timestamp, overall severity badge (CRITICAL / WARNING / INFO)
2. **Failure Summary** — 1-3 sentences. Include the error class (Connection, Permission, Validation, Data, Execution, Internal) if one applies.
3. **Evidence** — one `.evidence-item` per finding, each with source badge, finding text, and significance.
4. **Timeline** *(only if multiple events over time)* — chronological `.timeline-event` entries.
5. **What Was NOT Found** — one `.gap-item` per evidence source that returned empty/inconclusive. Each must say what was queried, that it was empty, and what the absence could mean.
6. **Possible Causes** — rank-ordered `.cause-item` entries. Each must cite supporting evidence numbers. Do NOT speculate beyond what evidence supports.
7. **Suggested Next Steps** — one `.next-step` per handoff action for HUMANS (not the agent).

### 3b. Save to the gallery

Call the `artifact_register` MCP tool:

```
artifact_register(
    title="Diagnostic Report — <brief failure description>",
    description="Infrastructure failure investigation: <1-line summary>",
    content=<the HTML string>,
    content_type="html"
)
```

Then call `artifact_focus(artifact_id=<id from response>)` to open the report in the gallery.

### 3c. Conversation summary

After saving, present a brief inline summary: the failure summary and suggested next steps. Don't duplicate the full report — point the user to the gallery artifact for details.

---

## Anti-Patterns — NEVER Do These

- **NEVER attempt to fix the problem.** This skill produces a report, not a resolution.
- **NEVER read source code.** You don't have access to OSPREY internals and shouldn't try.
- **NEVER speculate beyond evidence.** If you don't have evidence for a cause, don't list it.
- **NEVER state a simulator model's failure reason from anything but its status value.** Log lines are context.
- **NEVER stop after the first empty result.** Every source in Phase 2 must be queried.
- **NEVER use the word "debug."** This is diagnosis and evidence gathering, not debugging.
- **NEVER suggest actions for yourself.** Next steps are for humans.
- **NEVER retry failed tools** as part of the investigation. Observe what happened; don't try to reproduce it.
