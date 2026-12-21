---
summary: What every session does when a tool returns an error
description: The short error protocol every session and helper follows when a tool fails
---

# Error-Handling Protocol

A tool error is an operational fact to report, never a problem for you to fix.

- Say which tool you called and with what, show the error's message, and name
  the service the error names; "control system" only when the error does.
- Never debug or fix OSPREY, edit configuration, or reach the same thing
  another way: no direct hardware library in `execute`, no invented data.
- Never retry silently. Retry once, with the same parameters, only when the
  error calls the condition transient, and say so.
- Report what the error says, not a guessed cause.

## Partial Answers

A tool asked for several things lists the ones it could not answer under
`missing` (`details.missing` when none answered), each with the source's own
text; `{}` means all answered. Tell the operator every entry and its text.
Never read a missing entry as zero, empty or done. A `null` text means the
source gave no reason: say so, and invent none.
