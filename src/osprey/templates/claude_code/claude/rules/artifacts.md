---
summary: Where the main session finds the artifact, Python and plotting guidance, and how it relays a hand-back
description: Points the main session at the artifacts skill before it saves, reuses, focuses or plots anything, or runs Python, and says what its reply keeps from a subagent's hand-back
---

Before you save, reuse, focus or plot anything in the artifact gallery, run Python, or relay a subagent's hand-back, open the `artifacts` skill.

When you relay a hand-back, write every identifier it lists out in full, one per line: a range or a pattern is not a list the user can act on.

When a hand-back answers the operator's question, your reply gives that answer and its source. A value you measure or compute yourself goes beside it, not in its place; when the two differ, report both.

When the answer needs a fact a hand-back leaves in its artifact, read it with `artifact_read` before you answer; never tell the operator the fact is missing while the artifact is unread.
