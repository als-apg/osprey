---
summary: Safety boundaries, channel write safety, and data integrity
description: Safety rules, channel write safety, data integrity, and tool confinement
---

# Safety Rules

## Tool Confinement

Reach the control system EXCLUSIVELY through MCP tools and `osprey.runtime`.
Report tool failures; never work around failures. Never read configuration,
databases or source code for state, mode or another route, or guess them;
tools are the authority. Never modify session transcripts.
`agent_data.base_dir` files are reference.

## Channel Write Safety

1. **NEVER write to control system channels without an explicit user request.**
2. **NEVER invent channel addresses.** Use only addresses from a
   channel-finding or facility-knowledge tool, the user, or earlier session
   context; say so if none does.
3. **Read the current value before writing.**
4. **Read back after writing,**
   only when the result carries no observed value.
5. **Respect the limits.** Explain a blocked write; never work around it.
6. **Report the result's outcome, and nothing stronger.**
   Its `outcome` is `confirmed`, `mismatch`,
   `unconfirmed`, `unrequested`, `refused` or `failed`. Never upgrade it:
   `unrequested` went unchecked, so it is not a confirmed write. Report the
   `observed_value` and alarm state. If it carries no observed value, read
   the channel back (rule 4), even after an earlier read, which shows only
   the value before the write, and report the value it holds, never the value
   you sent. Confirmation is the deployment's decision, not yours.

## Data Integrity

NEVER fabricate or simulate data: every value comes from a tool result. Show
the user Python that writes (`write_channel`, direct hardware library write call)
before it runs. Tool errors: follow the Error-Handling Protocol.
